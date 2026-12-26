# Data for Language Models <a id="chap_lm_data" name="chap_lm_data"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Document Extraction from Web Crawls](#sec_lm_crawl)
  - [Crawl Archives](#subsec_lm_crawl_warc)
    - [Charsets and Decoding](#subsec_lm_crawl_charset)
  - [Main-Content Extraction](#subsec_lm_crawl_extract)
    - [Code, Tables and Mathematics](#subsec_lm_crawl_structure)
  - [Language Identification and Normalization](#subsec_lm_crawl_lid)
    - [Unicode Normalization](#subsec_lm_crawl_unicode)
  - [Personal Data, Rights and the Manifest](#subsec_lm_crawl_rights)
    - [The Manifest](#subsec_lm_crawl_manifest)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Quality Filtering](#sec_lm_quality_filtering)
  - [Filters Without Labels](#subsec_lm_quality_rules)
    - [Heuristic Rules](#heuristic-rules)
    - [Perplexity Filters](#subsec_lm_quality_ppl)
  - [Classifiers on Model Labels](#subsec_lm_quality_classifier)
    - [Label Noise and the F1 Ceiling](#subsec_lm_quality_ceiling)
  - [Choosing a Threshold](#subsec_lm_quality_threshold)
  - [Auditing Removals](#subsec_lm_quality_audit)
  - [The Filter in the Pipeline](#subsec_lm_quality_pipeline)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Deduplication and Decontamination](#sec_lm_dedup)
  - [Exact Duplicates](#subsec_lm_dedup_exact)
  - [MinHash and Banding](#subsec_lm_dedup_minhash_banding)
    - [Similarity as Set Overlap](#subsec_lm_dedup_jaccard)
    - [MinHash](#subsec_lm_dedup_minhash)
    - [Banding and the S-Curve](#subsec_lm_dedup_lsh)
  - [From Pairs to a Deduplicated Corpus](#subsec_lm_dedup_cluster)
    - [Substring Duplicates](#subsec_lm_dedup_substring)
    - [Semantic Duplicates](#subsec_lm_dedup_semantic)
  - [Decontamination](#subsec_lm_dedup_decontam)
    - [The Version-1 Manifest](#subsec_lm_dedup_manifest)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Data Mixtures](#sec_lm_data_mixtures)
  - [Mixture Weights as Hyperparameters](#subsec_lm_mix_weights)
    - [Temperature Sampling and Repetition](#subsec_lm_mix_temperature)
  - [Proxy Runs and Regression](#subsec_lm_mix_regmix)
    - [The Proxy Model](#subsec_lm_mix_proxy)
    - [The Run Design](#subsec_lm_mix_design)
    - [Regression and Its Noise Floor](#subsec_lm_mix_floor)
  - [Choosing a Mixture](#subsec_lm_mix_choose)
    - [DoReMi](#subsec_lm_mix_doremi)
    - [Four Arms Compared](#subsec_lm_mix_arms)
  - [Annealing and Curricula](#subsec_lm_mix_anneal)
    - [Annealing Gains and Recency](#subsec_lm_mix_recency)
    - [Curricula of Two Released Models](#subsec_lm_mix_cases)
  - [Transfer Across Scale](#subsec_lm_mix_transfer)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Synthetic and Rephrased Data](#sec_lm_synthetic_data)
  - [Kinds of Synthetic Data](#subsec_lm_synth_kinds)
  - [Rephrasing the Web](#subsec_lm_synth_rephrase)
    - [Generating from Seeds](#subsec_lm_synth_seeds)
    - [Checking Generated Text](#subsec_lm_synth_checks)
  - [Equal Budgets and Fair Accounting](#subsec_lm_synth_arms)
    - [The Five Arms](#subsec_lm_synth_build)
    - [Real and Rephrased Validation](#subsec_lm_synth_results)
  - [Recursive Training and Collapse](#subsec_lm_synth_collapse)
  - [Licences and Disclosure](#subsec_lm_synth_rights)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Tokenizers at Scale](#sec_lm_tokenizers)
  - [The Unigram Model](#subsec_lm_tok_unigram)
  - [The Tokenization Premium](#subsec_lm_tok_premium)
    - [Bits per Byte and the Choice of Algorithm](#subsec_lm_tok_bpb)
  - [Vocabulary Size and Pre-Tokenization](#subsec_lm_tok_vocab)
    - [Numbers, Whitespace and Code](#subsec_lm_tok_digits)
  - [Extending a Trained Vocabulary](#subsec_lm_tok_extend)
    - [Initialization at Step Zero](#subsec_lm_tok_step0)
    - [Continued Training](#subsec_lm_tok_ext_train)
    - [Byte Patches](#subsec_lm_tok_patches)
  - [The Reference Tokenizer and Its Shards](#subsec_lm_tok_reference)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)

<!-- For maintainers. Plan: docs/llm/language_models_part_plan.md, "Chapter 3
Data for Language Models"; blueprint docs/llm/blueprints/ch03_data.md. The
plan's Further Reading entry for this chapter is "none", so the chapter has
no further-reading notebook. Rights: Common Crawl text is never committed or
hosted, only pins, manifests and hashes. -->

By now you can download a pretrained model and measure what it does
([Chapter 18](24_chapter_lm-01-pretrained.md#chap_lm_pretrained)). The text it learned from was prepared by
someone else and, for many released models, never published; yet preparing
it is a large part of the work of training a language model. It starts from
billions of web pages, and every decision made before the first batch
changes what the model can ever learn: what to extract from a page, what to
throw away, what to read twice, and how to cut the rest into tokens.

For a long time such decisions were made by rules of thumb and seldom
published. The open corpora of the last few years publish the pipeline
together with the experiments behind it, so that others can check a choice
about data. This chapter builds one that a single machine can hold, from a
record of a web crawl to a token in a file on disk. It measures what each
step changes and writes every decision into a manifest, so that the corpus
can be rebuilt from hashes, audited, and corrected when a page has to be
removed.

The chapter moves in three steps. The first decides which documents exist:
it extracts text from pages ([Section 20.1](#sec_lm_crawl)), filters the text and
audits whose pages the filters remove ([Section 20.2](#sec_lm_quality_filtering)),
and takes out near-copies and leaked test items ([Section 20.3](#sec_lm_dedup)).
These steps are measured on the documents of a quarter of one Common Crawl
archive file, each set beside the text that FineWeb, a released corpus, kept
from the same record. The second step decides how often a model reads each
kind of text, and there the measure is a model: small proxy runs choose the
domain weights ([Section 20.4](#sec_lm_data_mixtures)) and test whether text
rewritten by a model can stretch a source that has run short
([Section 20.5](#sec_lm_synthetic_data)). The third cuts the text into tokens and
writes the files on which [Chapter 21](24_chapter_lm-04-pretraining.md#chap_lm_pretraining) trains the book's
reference model ([Section 20.6](#sec_lm_tokenizers)). The second and third steps start from
FineWeb-Edu as released, which holds far more text.

Streaming the token files into training batches belongs to the next chapter,
and the data that teach a model to follow instructions and preferences
belong to [Fine-Tuning](24_chapter_lm-07-finetuning.md#chap_lm_finetuning) and [Preference Optimization and Reinforcement Learning](24_chapter_lm-08-rl.md#chap_lm_rl). We assume
you know byte-level BPE ([Section 8.2](13_chapter_recurrent-neural-networks.md#sec_text-sequence)), why bits per byte can
compare models with different tokenizers ([Likelihood of Running Text](24_chapter_lm-01-pretrained.md#subsec_lm_bpb)), how a
paired comparison puts an error bar on a difference
([Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites)), and what a text embedding is
([Section 19.3](24_chapter_lm-02-encoders.md#sec_lm_text_embeddings)).

The long computations, labelling pages with a model of 27 billion parameters
and training dozens of small language models, ran once on four 24 GB GPUs,
and their results ship with the book. Each notebook downloads them, checks
them against its configuration and repeats a small part; without a GPU it
skips what needs one and says so. Common Crawl grants no licence for the
pages it archives, so the book publishes only byte ranges and hashes, from
which the notebooks rebuild the documents. No notebook calls a paid service.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, read the FineWeb blog post, the data chapters of the Smol Training
Playbook and the pipeline guide of the `tokenizers` library: between them
they cover how a filter is tested by training on its output, how a mixture
is planned, and how a tokenizer is assembled. The chapter has no notebook of
further reading.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) has lectures on data sources, filtering, deduplication, mixing and tokenization, and an assignment that turns Common Crawl into filtered, deduplicated training data, the pipeline of [Section 20.1](#sec_lm_crawl), [Section 20.2](#sec_lm_quality_filtering) and [Section 20.3](#sec_lm_dedup).
- [Stanford CS224N](https://web.stanford.edu/class/cs224n/) and [CMU 11-711: Advanced Natural Language Processing](https://cmu-l3.github.io/anlp-spring2026) each give lectures to pretraining and its data, a shorter route through the questions of this chapter.
- Chapter 6 of the [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/en/chapter6/1) trains tokenizers with the `tokenizers` library. Read it before [Section 20.6](#sec_lm_tokenizers) if the library is new to you.

**Building a web corpus**

- The [FineWeb blog post](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) describes how FineWeb chose its extractor, filters and deduplication by training small models on the output of each candidate, the method behind [Section 20.1](#sec_lm_crawl) to [Section 20.3](#sec_lm_dedup) and the proxy runs of [Section 20.4](#sec_lm_data_mixtures). Take the method; its numbers belong to its scale.
- Common Crawl's [getting-started page](https://commoncrawl.org/get-started) explains how its archives are organized and fetched, and the [trafilatura documentation](https://trafilatura.readthedocs.io/) lists the extraction options that [Section 20.1](#sec_lm_crawl) compares with FineWeb's settings.
- [Datatrove](https://github.com/huggingface/datatrove) is the library that built FineWeb: readers, extractors, the heuristic filters that [Section 20.2](#sec_lm_quality_filtering) checks its own rules against, and the MinHash stages of [Section 20.3](#sec_lm_dedup).
- The [FineWeb-Edu dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) gives the rubric, the classifier and the share of documents kept, the recipe that [Section 20.2](#sec_lm_quality_filtering) rebuilds with a newer labeller. [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) is its multilingual counterpart, whose slices [Section 20.2](#sec_lm_quality_filtering) and [Section 20.6](#sec_lm_tokenizers) use.
- [datasketch](https://github.com/ekzhu/datasketch) implements MinHash and banding and serves [Section 20.3](#sec_lm_dedup) as an independent check, and [deduplicate-text-datasets](https://github.com/google-research/deduplicate-text-datasets) is the suffix-array deduplicator whose method that section writes out on a small sample.
- The [dataset cards](https://huggingface.co/docs/hub/datasets-cards) of the Hugging Face Hub and [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) set the standard for documenting a corpus that the manifest and card of [Section 20.1](#sec_lm_crawl) follow.

**Mixtures and generated text**

- The [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) plans the data of a small model from start to finish, with chapters on mixtures, annealing and synthetic data that accompany [Section 20.4](#sec_lm_data_mixtures) and [Section 20.5](#sec_lm_synthetic_data).
- The reference implementations of [RegMix](https://github.com/sail-sg/regmix) and [DoReMi](https://github.com/sangmichaelxie/doremi) are the full-scale versions of the two methods that [Section 20.4](#sec_lm_data_mixtures) builds in miniature, and the [Dolma 3 pool card](https://huggingface.co/datasets/allenai/dolma3_pool) lists the sources behind the released mixture that the section reads as a case study.
- The cards of [Nemotron-CC-v2](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2) and [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) describe a rephrased crawl and a corpus generated from seeds, with their generators, prompts and licences, the two kinds of synthetic data of [Section 20.5](#sec_lm_synthetic_data).

**Tokenizers**

- The [pipeline guide](https://huggingface.co/docs/tokenizers/pipeline) of the `tokenizers` library explains the normalizer, pre-tokenizer, model and decoder from which [Section 20.6](#sec_lm_tokenizers) assembles the reference tokenizer.
- [SentencePiece](https://github.com/google/sentencepiece) trains the unigram and BPE models that [Section 20.6](#sec_lm_tokenizers) compares, and its documentation states the normalization defaults that the section turns off.
- [minbpe](https://github.com/karpathy/minbpe) writes byte-level BPE in a few hundred lines, a second implementation to read beside the tokenizer of [Section 8.2](13_chapter_recurrent-neural-networks.md#sec_text-sequence).

## Document Extraction from Web Crawls <a id="sec_lm_crawl" name="sec_lm_crawl"></a>

Open a news article in a browser and you see the article. The page the
server sent holds more: a navigation menu, a cookie banner, a column of
related links, a footer of legal notices, and perhaps a table or a block of
code inside the article itself. The models of [Chapter 18](24_chapter_lm-01-pretrained.md#chap_lm_pretrained)
were trained mostly on such pages, and the web does not arrive as text.
Something has to decide which part of each page is the document.

That something is an *extractor*, a program that turns a page's HTML into
plain text, and its decision is final. A paragraph it drops is never seen by
the model, however long we train. A menu it keeps is learned as if someone
had written it as prose. Extraction decides what the model can ever learn,
before any filter, deduplication or tokenizer has a say.

This section follows one archive file of Common Crawl, the public crawl
behind nearly every open pretraining corpus, from its raw bytes to documents
with a manifest that lets anyone rebuild them. On the way we compare three
extractors with the text Common Crawl ships beside its archives, and we
identify the language, normalize the characters and remove the email
addresses of every document that survives. Our reference is FineWeb
(Penedo et al., 2024), a released corpus built from the
same archive file, so every record we keep has a production pipeline's text
beside ours.

<a id="crawl-imports" name="crawl-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="crawl-extras" name="crawl-extras"></a>

```python
%%tab pytorch
import collections
import concurrent.futures
import gzip
import hashlib
import importlib.metadata
import io
import itertools
import json
import multiprocessing
import os
import pathlib
import re
import textwrap
import unicodedata
import warnings
import pandas as pd
from warcio.archiveiterator import ArchiveIterator
```

Everything below runs on a CPU in a few minutes; the first run also
downloads 256 MiB of the archive and its 102 MB text file. Every step is
deterministic given the pinned bytes and package versions, and the last cell
checks every number against the registered copy. Setting `D2L_RERUN` makes
a run write new copies of the named result files instead.

<a id="crawl-config" name="crawl-config"></a>

```python
%%tab pytorch
CRAWL_MIB = 256  # bytes of the pinned WARC range read (multiple of 16)
LID_MIN = 0.65   # FineWeb's English threshold on the fastText score
N_WORKERS = min(8, os.cpu_count())
OFFLINE = os.environ.get('D2L_OFFLINE') == '1'  # only verified local bytes
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'pin': ('lm-cc-warc-256m-v1', 'lm-cc-warc-256m-v1.pin.json'),
    'c0': ('lm-c0-docs-v1', 'lm-c0-docs-v1.jsonl.gz'),
    'crawl-results': ('lm-data-crawl-results-v1',
                      'lm-data-crawl-results-v1.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
print(f'CRAWL_MIB={CRAWL_MIB}, LID_MIN={LID_MIN}, N_WORKERS={N_WORKERS}, '
      f'OFFLINE={OFFLINE}, writing: {", ".join(sorted(RERUN)) or "none"}')
```

The registry holds no Common Crawl bytes. The entry `lm-cc-warc-256m-v1` is a
*pin*: the archive's URL, the byte range we read and a SHA-256 hash for every
16 MiB block of it. The bytes come from Common Crawl's servers and stay in a
local cache: Common Crawl grants no licence for the pages it archives. The book publishes only FineWeb's text for the records of our
range (under FineWeb's ODC-By licence) and files of counts, offsets and
hashes. The second cell pins, by revision, the datasets and models of the
whole chapter.

<a id="crawl-data-hub" name="crawl-data-hub"></a>

```python
%%tab pytorch
#@save
d2l.DATA_HUB['lm-cc-warc-256m-v1'] = (  # pin only: URLs, sizes, SHA-256s
    d2l.LM_DATA_URL + 'lm-cc-warc-256m-v1.pin.json',
    '9444225da3dd569d00b801ad9ae1455431dc1b01')
d2l.DATA_HUB['lid.176.ftz'] = (  # fastText, 176 languages, CC BY-SA 3.0
    'https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz',
    '86d1b630ba55a5040231eda9fe24a7befdc411f2')
d2l.DATA_HUB['lm-data-fineweb-ref-v1'] = (  # FineWeb rows of the range, ODC-By
    d2l.LM_DATA_URL + 'lm-data-fineweb-ref-v1.parquet',
    '45d4bbfee8c77d9f7d8955de9d03933254c77aaf')
d2l.DATA_HUB['lm-c0-docs-v1'] = (  # c0 rows: ids, offsets, hashes; no text
    d2l.LM_DATA_URL + 'lm-c0-docs-v1.jsonl.gz',
    '90120ce99b35b51e0e77da6f2c94f2a5f3e5f24c')
d2l.DATA_HUB['lm-data-crawl-results-v1'] = (  # the section's measured values
    d2l.LM_DATA_URL + 'lm-data-crawl-results-v1.json',
    '92c91643a63f00e8e1cd666cad58e22c18eeb43c')
```

<a id="crawl-sources" name="crawl-sources"></a>

```python
%%tab pytorch
#@save
LM_DATA_SOURCES = {  # name: (kind, Hub repository, revision, licence)
    'fineweb': ('dataset', 'HuggingFaceFW/fineweb',
                '9bb295ddab0e05d785b879661af7260fed5140fc', 'odc-by'),
    'fineweb-edu': ('dataset', 'HuggingFaceFW/fineweb-edu',
                    '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9', 'odc-by'),
    'fineweb-2': ('dataset', 'HuggingFaceFW/fineweb-2',
                  'af9c13333eb981300149d5ca60a8e9d659b276b9', 'odc-by'),
    'edu-annotations': ('dataset', 'HuggingFaceFW/fineweb-edu-llama3-annotations',
                        '72df4c92fb1b48beceb16016e8f695ec40a6c3a5', 'odc-by'),
    'finemath': ('dataset', 'HuggingFaceTB/finemath',
                 'e92b25a616738fe95dc186b64dfb19f9c8525594', 'odc-by'),
    'codeparrot-clean': ('dataset', 'codeparrot/codeparrot-clean',
                         '35a59fb025bc0a102f7d96eac09d145b896d487b', 'per-file'),
    'belebele': ('dataset', 'facebook/belebele',
                 '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2', 'cc-by-sa-4.0'),
    'cosmopedia': ('dataset', 'HuggingFaceTB/cosmopedia',
                   '0ae6ec63f91742bd2d1eaef4f02232c55d719385', 'apache-2.0'),
    'mmlu': ('dataset', 'cais/mmlu',
             'c30699e8356da336a370243923dbaf21066bb9fe', 'mit'),
    'fineweb-edu-classifier': ('model', 'HuggingFaceFW/fineweb-edu-classifier',
                               '284663cbb2dabf9bda30d8f8cc49601251ee1631',
                               'apache-2.0')}
```

### Crawl Archives <a id="subsec_lm_crawl_warc" name="subsec_lm_crawl_warc"></a>

Since 2008 Common Crawl has crawled the web again and again, lately every
month or two and a few billion pages at a time. It publishes each crawl as
tens of thousands of archive files in the WARC format (Web ARChive, a
standard of the web-archiving community). A WARC file is a sequence of
*records*, and every fetch leaves three of them. A `request` record holds
the HTTP request the crawler sent, a `response` record the server's whole
reply, headers and body, and a `metadata` record what the crawler noted
about the fetch. One `warcinfo` record at the
start describes the crawl itself. Each record begins with a header that
holds a unique record id, the URL, the date and the length of what follows.

From each WARC file Common Crawl derives two more. A WAT file holds the
metadata and links of each page as JSON, and a WET file holds plain text in
`conversion` records, each pointing back to its response through a
`WARC-Refers-To` header. A WET file is about a tenth of the size of its WARC
file, and it is the cheapest way to get text out of a crawl. Several early
corpora used it. We will see what it keeps.

One design decision makes the format easy to sample. Each record is
compressed as its own gzip member, and a gzip file may be a concatenation of
members, so decompression can start at any member boundary. A client that
asks the server for the first $n$ bytes with an HTTP `Range` request gets a
valid sequence of complete records followed by one member that the cut has
split. That last member has to be counted and dropped, never parsed into half
a record. `iter_warc` does this. It decompresses member by member, parses
each record's WARC header and, for a response, the HTTP status line and
headers, and counts every record type in `stats`.

<a id="crawl-warc-def" name="crawl-warc-def"></a>

```python
%%tab pytorch
#@save
WarcRecord = collections.namedtuple(
    'WarcRecord', 'id type url date status mime offset length headers body')

#@save
def iter_warc(source, n_bytes=None, types=('response',), *, stats=None):
    """Yield the WARC records of the given types (None: all) from a local
    path or a URL, reading only the first n_bytes (a Range request for a
    URL). Each gzip member is decompressed on its own; offset and length
    are the member's compressed byte range. A member cut off by the end of
    the input is not yielded: it is counted in stats['truncated'], beside
    one count per record type (stats is a dict the caller passes)."""
    for offset, length, raw in d2l._gzip_members(
            d2l._warc_chunks(source, n_bytes)):
        if raw is None:
            if stats is not None:
                stats['truncated'] = stats.get('truncated', 0) + 1
            continue
        rec = d2l._warc_parse(raw, offset, length)
        if stats is not None:
            stats[rec.type] = stats.get(rec.type, 0) + 1
        if types is None or rec.type in types:
            yield rec
```

`fetch_warc_range` reads the pin, requests the bytes block by block, and
checks each 16 MiB block against its hash before it writes the block to the
cache. A shorter prefix can therefore be verified on its own, and an
interrupted download resumes at the first missing block. With
`D2L_OFFLINE=1` the function uses only a verified local copy and otherwise
stops with instructions for fetching one.

<a id="crawl-fetch-def" name="crawl-fetch-def"></a>

```python
%%tab pytorch
#@save
def fetch_warc_range(pin='lm-cc-warc-256m-v1', n_bytes=None, cache_dir=None,
                     *, which='warc'):
    """Local path of the pinned Common Crawl bytes: which='warc' gives the
    first n_bytes of the pinned range (a multiple of the 16 MiB block; None
    for the whole range), fetched with Range requests and checked block by
    block against the pin's SHA-256s; which='wet' gives the whole WET file
    of the same segment, checked as one file. With D2L_OFFLINE=1 only a
    verified local copy is used. The bytes stay in cache_dir (default
    ../data/lm/cc); they are never committed or uploaded."""
    import pathlib
    with open(d2l.download_keyed(pin)) as f:
        spec = json.load(f)
    cache = pathlib.Path(cache_dir or os.path.join('..', 'data', 'lm', 'cc'))
    cache.mkdir(parents=True, exist_ok=True)
    offline = os.environ.get('D2L_OFFLINE') == '1'
    if which == 'wet':
        if n_bytes is not None:
            raise ValueError('the WET file is fetched and checked whole')
        return d2l._fetch_whole(spec['wet'], cache, offline)
    if which != 'warc':
        raise ValueError(f"which is 'warc' or 'wet', not {which!r}")
    warc, block = spec['warc'], spec['warc']['block_bytes']
    n_bytes = warc['n_bytes'] if n_bytes is None else n_bytes
    if n_bytes % block or not 0 < n_bytes <= warc['n_bytes']:
        raise ValueError(f'n_bytes must be a multiple of {block} up to '
                         f'{warc["n_bytes"]}')
    path = cache / f'{pin}.warc.gz'
    have = d2l._verified_blocks(path, warc['block_sha256'], block,
                                n_bytes // block)
    if have * block < n_bytes:
        if offline:
            raise RuntimeError(
                f'D2L_OFFLINE=1 and {path} holds {have} verified blocks of '
                f'{n_bytes // block}: run once with network access, or fetch '
                f'bytes 0-{n_bytes - 1} of {warc["url"]} into {path}')
        d2l._fetch_blocks(warc, path, have, n_bytes // block)
    return path
```

We start with one record. The next cell parses the first 4 MiB of the range
and picks, by a rule it prints, the first successful HTML response that holds
a table or a block of preformatted text and that FineWeb kept. It shows the
record three ways: the HTML as a skeleton of its first 25 elements, each run
of text replaced by its length; the WET text as counts; and the text FineWeb
extracted from the same record. We print no text of our own from the crawl,
only FineWeb's, whose licence lets us show it.

<a id="crawl-opening" name="crawl-opening"></a>

```python
%%tab pytorch
path = d2l.fetch_warc_range(n_bytes=16 * 2**20)  # block 0, SHA-256 checked
head_stats = {}
head = list(d2l.iter_warc(path, n_bytes=4 * 2**20, types=None,
                          stats=head_stats))
print('records in the first 4 MiB:',
      ', '.join(f'{k} {v}' for k, v in head_stats.items()))
fineweb = pd.read_parquet(d2l.download_keyed('lm-data-fineweb-ref-v1')
                          ).set_index('id')

def pick(records):
    """First HTTP-200 HTML response with a <pre> or <table> element, at
    least 2,000 characters of trafilatura text and a FineWeb row."""
    for r in records:
        if (r.type, r.status, r.mime) != ('response', 200, 'text/html') or \
                r.id not in fineweb.index:
            continue
        page = d2l.decode_body(r.body, r.headers)[0]
        text = (d2l.extract_text(page, url=r.url)
                if re.search(r'<(pre|table)\b', page, re.I) else None)
        if text and len(text) >= 2000:
            return r, page, text

found, where = pick(head), 'the first 4 MiB'
if found is None:
    found, where = (pick(d2l.iter_warc(path, n_bytes=16 * 2**20)),
                    'the first 16 MiB block')
record, page, ours_text = found
print(f'rule: first HTTP-200 text/html response with <pre> or <table>,\n'
      f'  >= 2,000 characters of trafilatura text and a FineWeb row; found in '
      f'{where}')
print(f'record {record.id}\n  {record.url}\n')
print(f'(1) HTML: {len(record.body):,} bytes; first 25 elements of <body>:')
print('\n'.join(d2l.html_skeleton(page, 25)))
wet_record = next(r for r in d2l.iter_warc(d2l.fetch_warc_range(which='wet'),
                                    types=('conversion',))
           if r.headers.get('WARC-Refers-To') == record.id)
lines = wet_record.body.decode('utf-8').splitlines()
short = [len(l.strip()) < 30 for l in lines]
run = max(len(list(g)) for k, g in itertools.groupby(short) if k) \
    if any(short) else 0
print(f'\n(2) WET text: {sum(map(len, lines)):,} characters in {len(lines)} '
      f'lines, {np.mean(short):.0%} of them under 30 characters;\n'
      f'  longest run of short lines (a menu signature): {run}')
fw = fineweb.loc[record.id, 'text']
mask = lambda t: re.sub(r'\S+@\S+|\b(?:\d{1,3}\.){3}\d{1,3}\b', '<PII>',
                        t or '')  # FineWeb replaced emails and IPv4s too
f1 = d2l.char_ngram_f1(mask(ours_text), mask(fw))[2]
print(f'\n(3) FineWeb text: {len(fw):,} characters; our trafilatura text: '
      f'{len(ours_text):,} characters;\n  character-5-gram F1 against FineWeb '
      f'{f1:.2f}')
print('first 300 characters of FineWeb\'s text:')
print(textwrap.fill(repr(fw[:300]), 96, initial_indent='  ',
                    subsequent_indent='  '))
print('(text: FineWeb, HuggingFaceFW/fineweb CC-MAIN-2025-05, ODC-By 1.0)')
```

Before reading those three views, look at the record counts. The first 4 MiB
hold 285 responses, and 572 records that are not documents at all: requests,
metadata and the description of the crawl. A pipeline that counted records
would overstate its corpus threefold.

The record is a page of the Apache HTTP Server manual on security. Its URL
contains `zh-cn`, yet its text is English, and FineWeb kept it as English: a
URL is no guide to a page's language. The skeleton is the boilerplate made
visible. The body opens with five short links (the manual's menu bar), a line
of 30 characters, a logo and a trail of five more links (the breadcrumbs)
before the first heading. The WET text shows the signature of that
boilerplate. A third of its 127
lines are shorter than 30 characters, with a run of six in a row, which is
what a menu looks like once the layout is gone. FineWeb's text begins with
the 30-character line, "Apache HTTP Server Version 2.4", and continues with
the article. The menu, the breadcrumbs and, curiously, the heading "Security
Tips" are gone. Our own trafilatura text agrees with FineWeb's to a
character-5-gram F1 of 0.96, the harmonic mean of the shares of each text's
five-character substrings found in the other. The WET text is about 3,000
characters longer than FineWeb's.

Our reader is short enough to read and too new to trust. `warcio`, the
library that web archives use, serves as the oracle: on the same 4 MiB both
must yield the same records, with the same ids, types, offsets, lengths and
body hashes.

<a id="crawl-warcio-oracle" name="crawl-warcio-oracle"></a>

```python
%%tab pytorch
with open(path, 'rb') as f:
    it = ArchiveIterator(io.BytesIO(f.read(4 * 2**20)))
    theirs = []
    try:
        for r in it:
            body = hashlib.sha256(r.raw_stream.read()).hexdigest()
            offset = it.get_record_offset()
            it.read_to_end(r)
            theirs.append((r.rec_headers.get_header('WARC-Record-ID'),
                           r.rec_type, offset, it.get_record_length(), body))
    except Exception:  # warcio may raise inside the cut-off member
        pass
mine = [(r.id, r.type, r.offset, r.length, hashlib.sha256(r.body).hexdigest())
        for r in head]
same = sum(a == b for a, b in zip(mine, theirs))
print(f'{same}/{len(mine)} records identical (id, type, offset, length, '
      f'body SHA-256);\nwarcio also yields {len(theirs) - len(mine)} partial '
      f'record(s) from the cut-off member,\n  which iter_warc counts as '
      f'truncated ({head_stats.get("truncated", 0)})')
assert same == len(mine) and len(theirs) - len(mine) == head_stats.get(
    'truncated', 0)
```

All 857 complete records agree. The one difference is the member the cut has
split: warcio hands it to the caller as a record, cut short, and a pipeline
that trusted it would store half a page. `iter_warc` counts it as truncated
instead.

Now the whole range, 256 MiB, a little under a quarter of the file.

<a id="crawl-scan" name="crawl-scan"></a>

```python
%%tab pytorch
path = d2l.fetch_warc_range(n_bytes=CRAWL_MIB * 2**20)
stats, index = {}, []
for r in d2l.iter_warc(path, n_bytes=CRAWL_MIB * 2**20, types=None,
                       stats=stats):
    index.append((r.id, r.type, r.url, r.date, r.status, r.mime, r.offset,
                  r.length, len(r.body)))
index = pd.DataFrame(index, columns=['id', 'type', 'url', 'date', 'status',
                                     'mime', 'offset', 'length', 'n_body'])
print(f'{CRAWL_MIB} MiB: {len(index):,} complete records, '
      f'{stats.get("truncated", 0)} truncated member at the cut')
print(index.type.value_counts().to_string(), '\n')
resp = index[index.type == 'response']
by_mime = resp.groupby(resp.mime.fillna('(none)')).agg(
    responses=('id', 'size'), status_200=('status', lambda s: (s == 200).sum()),
    median_body_bytes=('n_body', 'median'))
print(by_mime.sort_values('responses', ascending=False).head(6).to_string())
per_mib = len(resp) / CRAWL_MIB
print(f'\n{per_mib:.1f} responses per MiB; extrapolated to the whole '
      f'1,141,586,184-byte file:\n  about {per_mib * 1141586184 / 2**20:,.0f} '
      f'responses (assumes the prefix is representative)')
print('\nfirst 12 records (type, offset, compressed length):')
print(index[['type', 'offset', 'length']].head(12).to_string(index=False))
```

The range holds 29,195 complete records, of which 9,731 are responses, and
every response has status 200: Common Crawl keeps redirects and errors in
separate files. Almost all, 9,591, are HTML pages, with a median body of
about 71 KB. The first twelve records show the pattern of the file: one
`warcinfo` record, then a request, a response and a metadata record for each
fetch, each a separate member of a few hundred bytes to tens of kilobytes.

The last line of arithmetic deserves suspicion. At 38 responses per MiB, the
whole file would hold about 41,000 responses, but only if the range is
representative of the file. The first 4 MiB already show why that is a real
assumption: they held 285 responses, about 71 per MiB, and extrapolating from
them would have predicted some 18,000 responses in the range, almost twice
the number it holds.

A crawl is not the web either. It samples URLs by the crawler's own
priorities, it misses pages behind logins, paywalls and `robots.txt`
exclusions, and it sees only the HTML a server sends, not what JavaScript
adds later in the browser. In the terms of
[Section 3.6](08_chapter_linear-classification-02-environment-and-distribution-shift.md#sec_environment-and-distribution-shift), a corpus built from it is
a shifted sample of what people write.

#### Charsets and Decoding <a id="subsec_lm_crawl_charset" name="subsec_lm_crawl_charset"></a>

A response body is bytes, and an extractor wants characters. Decoding every
body as UTF-8 is the obvious choice and a silent mistake. A page served in
Windows-1251 or Shift-JIS and decoded as UTF-8 turns into replacement
characters (U+FFFD), and a UTF-8 page decoded as Latin-1 turns into the wrong
letters without any error at all. Browsers settle the question with a chain
of evidence, and so does `d2l.decode_body`. It tries, in order, the charset
named in the HTTP `Content-Type` header, a `<meta charset>` declaration in
the first 4 KiB of the page, and the statistical detector of the
`charset_normalizer` package; only then does it fall back to UTF-8 with
replacements. A declared charset is accepted if it decodes the body with at
most one replacement character per thousand, because servers sometimes
declare a charset that their pages do not use. The function returns which
link of the chain decided, and every document's log records it. On our range
(the extraction cell below prints the counts) the header decides for 8,606
of the 9,591 HTML pages, the meta tag for 850 and the detector for 125;
10 pages fall through to the fallback.

### Main-Content Extraction <a id="subsec_lm_crawl_extract" name="subsec_lm_crawl_extract"></a>

Most of a page's text is not its content. Menus, breadcrumbs, cookie
notices, share buttons, lists of related articles and footers make up the
*boilerplate*, repeated on every page of a site, and a model trained on it
learns to write menus. A main-content extractor tries to keep the article and
drop the rest, and its only evidence is the page's structure: which blocks
are long, which consist mostly of links, which tags and class names surround
them. We compare four sources of text for every HTML page.

- **WET**, Common Crawl's own conversion, keeps all visible text, one line
  per block. It has no main-content detection at all.
- **trafilatura** (Barbaresi, 2021) walks the document tree and scores
  elements by their text length, their link density and their tag and class
  names, falling back to older algorithms when its own result looks too
  short. RefinedWeb (Penedo, 2023) and FineWeb extracted their
  text with it.
- **Resiliparse**, from the ChatNoir web search project, is written in C++
  for speed. DCLM (Li and colleagues, 2024) compared it with trafilatura and
  WET text by training models on each. Both libraries gave better models
  than WET text, by similar margins, and DCLM chose Resiliparse because it is
  much faster.
- **naive** is our own, and it shows the mechanism in forty lines. It splits
  the page into blocks at block-level tags, counts each block's characters
  and the characters inside its links, and keeps a block with at least 40
  characters of which at most a third is link text. A shorter block of at
  least 15 characters that passes the same link test is kept too if it lies
  within two blocks of a kept one, so that a short line between two
  paragraphs survives. The rule follows the link-density heuristics of
  earlier boilerplate removers such as jusText, and its thresholds are round
  numbers chosen before any measurement, not tuned.

<a id="crawl-extract-def" name="crawl-extract-def"></a>

```python
%%tab pytorch
#@save
NAIVE_BLOCK_TAGS = {'p', 'div', 'li', 'td', 'th', 'tr', 'pre', 'h1', 'h2',
                    'h3', 'h4', 'h5', 'h6', 'section', 'article', 'main',
                    'blockquote', 'ul', 'ol', 'table', 'header', 'footer',
                    'nav', 'aside', 'form'}

#@save
def naive_blocks(page):
    """The text blocks of a page, split at block-level tags, as (text,
    characters of link text) pairs; a <pre> block keeps its lines.
    Comments, <head>, scripts and styles are removed first."""
    import html
    page = re.sub(r'<!--.*?-->|<(head|script|style|noscript|template)\b'
                  r'.*?</\1\s*>', ' ', page, flags=re.S | re.I)
    blocks, parts, in_a, pre = [], [], 0, 0  # parts: (string, in a link)

    def flush():
        raw = ''.join(s for s, _ in parts)
        text = ('\n'.join(l.rstrip() for l in raw.strip('\n').splitlines())
                if pre else ' '.join(raw.split()))
        links = sum(len(s.strip()) for s, link in parts if link)
        if text:
            blocks.append((text, min(links, len(text))))
        parts.clear()

    for m in re.finditer(r'<(/?)([A-Za-z][\w:-]*)[^>]*>|(<|[^<]+)', page):
        close, tag, data = m.group(1), (m.group(2) or '').lower(), m.group(3)
        if data is not None:
            parts.append((html.unescape(data), in_a > 0))
        elif tag in d2l.NAIVE_BLOCK_TAGS:
            flush()  # a block tag, opening or closing, ends a block
            pre = max(0, pre + (tag == 'pre') * (-1 if close else 1))
        elif tag == 'a':
            in_a = max(0, in_a + (-1 if close else 1))
        elif tag == 'br':
            parts.append(('\n', False))
    flush()
    return blocks

#@save
def extract_text(html, method='trafilatura', url=None):
    """The main text of a page, or None. 'naive': blocks with at least 40
    characters of which at most a third is link text, plus their
    neighbours within two blocks that have at least 15 characters and pass
    the same link-density test; 'trafilatura' and 'resiliparse': the two
    libraries' main-content extraction."""
    import logging
    if method == 'naive':
        blocks = d2l.naive_blocks(html)
        dense = [len(t) >= 15 and l <= 0.33 * len(t) for t, l in blocks]
        core = [i for i, (t, l) in enumerate(blocks)
                if len(t) >= 40 and dense[i]]
        keep = sorted({j for i in core for j in range(i - 2, i + 3)
                       if 0 <= j < len(blocks) and dense[j]})
        text = '\n'.join(blocks[j][0] for j in keep)
    elif method == 'trafilatura':
        import trafilatura
        logging.getLogger('trafilatura').setLevel(logging.CRITICAL)
        text = trafilatura.extract(html, url=url, include_tables=True,
                                   favor_precision=False)
    elif method == 'resiliparse':
        from resiliparse.extract.html2text import extract_plain_text
        text = extract_plain_text(html, main_content=True)
    else:
        raise ValueError(f'unknown method {method!r}')
    return text if text and text.strip() else None
```

Five hand-built pages pin down what the naive extractor keeps: an article
with a menu and a sidebar, a forum thread, a table, a code block and an empty
page. The table records a failure on purpose. Its cells are too short to be
blocks, so the extractor keeps the sentence above the table and loses the
table.

<a id="crawl-naive-fixtures" name="crawl-naive-fixtures"></a>

```python
%%tab pytorch
#@save
NAIVE_FIXTURES = {  # name: (HTML, the naive extractor's expected output)
    'article with sidebar': (
        '<html><body><nav><a href="/">Home</a> <a href="/news">News</a> '
        '<a href="/about">About us</a></nav><article><h1>Rain returns to '
        'the valley</h1><p>After eleven dry months the first storm of the '
        'season reached the valley on Tuesday night.</p><p>Farmers said '
        'the rain came too late for the barley but in time for the '
        'vines.</p></article><aside><ul><li><a href="/a">Most read: the '
        'new bridge opens</a></li><li><a href="/b">Weather for the '
        'weekend ahead</a></li></ul></aside></body></html>',
        'Rain returns to the valley\nAfter eleven dry months the first '
        'storm of the season reached the valley on Tuesday night.\nFarmers '
        'said the rain came too late for the barley but in time for the '
        'vines.'),
    'forum': (
        '<html><body><div class="post"><div class="user"><a href="/u/7">'
        'mira_k</a></div><div class="msg">Has anyone managed to compile '
        'the driver on the new kernel? It fails at the linking step for '
        'me.</div></div><div class="post"><div class="user"><a href="/u/9">'
        'ole</a></div><div class="msg">Yes, you need the headers package '
        'for your exact kernel version, then rebuild.</div></div>'
        '</body></html>',
        'Has anyone managed to compile the driver on the new kernel? It '
        'fails at the linking step for me.\nYes, you need the headers '
        'package for your exact kernel version, then rebuild.'),
    'table': (
        '<html><body><p>Monthly rainfall at the station, in millimetres, '
        'for the first quarter:</p><table><tr><th>Month</th><th>Rain</th>'
        '</tr><tr><td>January</td><td>82</td></tr><tr><td>February</td>'
        '<td>61</td></tr></table></body></html>',
        'Monthly rainfall at the station, in millimetres, for the first '
        'quarter:'),  # the cells are too short: the table is lost
    'pre': (
        '<html><body><p>The loop below sums the first hundred integers '
        'and prints the result:</p><pre>total = 0\nfor i in range(100):\n'
        '    total += i\nprint(total)</pre></body></html>',
        'The loop below sums the first hundred integers and prints the '
        'result:\ntotal = 0\nfor i in range(100):\n    total += i\n'
        'print(total)'),
    'empty': ('<html><head><title>x</title></head><body></body></html>',
              None)}

for name, (page, want) in d2l.NAIVE_FIXTURES.items():
    got = d2l.extract_text(page, method='naive')
    print(f'{name:22s} {"as expected" if got == want else "DIFFERS"}')
    assert got == want, (name, got)
```

Now the real pages. The next cell runs the three extractors on every HTML
response of the range in eight worker processes and joins the WET text by
`WARC-Refers-To`. It also sorts each page into classes by markers in its
HTML. A page is *code* if it has a `<pre>` or `<code>` block of at least
three lines and *table* if a table has at least four cells. It is *math* if
it holds TeX in MathML annotations, MathJax scripts or the alt text of
images, and *prose* if it has none of these and at least 200 characters of
paragraph text. A page may be in several classes.

<a id="crawl-extract" name="crawl-extract"></a>

```python
%%tab pytorch
html_rows = index[(index.type == 'response') & (index.status == 200) &
                  (index.mime == 'text/html')]
jobs = [(str(path), int(o), int(l))
        for o, l in zip(html_rows.offset, html_rows.length)]
d2l.download_keyed('lid.176.ftz')  # once, before the workers start
with concurrent.futures.ProcessPoolExecutor(
        N_WORKERS, mp_context=multiprocessing.get_context('spawn')) as ex:
    pages = list(ex.map(d2l.extract_page, jobs, chunksize=200))
wet, cld2 = {}, {}  # WET text and Common Crawl's CLD2 label by record id
ids = {p['id'] for p in pages}
for r in d2l.iter_warc(d2l.fetch_warc_range(which='wet'),
                       types=('conversion',)):
    rid = r.headers.get('WARC-Refers-To')
    if rid in ids:
        wet[rid] = r.body.decode('utf-8')
        cld2[rid] = r.headers.get('WARC-Identified-Content-Language', '')
for p in pages:
    p['texts']['wet'] = wet.get(p['id'])
EXTRACTORS = ['wet', 'naive', 'trafilatura', 'resiliparse']
CLASSES = ['prose', 'code', 'table', 'math']
sources = collections.Counter(p['charset_source'] for p in pages)
print(f'{len(pages):,} HTTP-200 HTML responses; charset from: '
      + ', '.join(f'{k} {v:,}' for k, v in sources.most_common()))
print('pages per class (a page may be in several):',
      {c: sum(c in p['struct']['classes'] for p in pages) for c in CLASSES})
print(pd.DataFrame({
    'empty output': [np.mean([not p['texts'][m] for p in pages])
                     for m in EXTRACTORS],
    'documents/s per core': [None] + [len(pages) / sum(
        p['secs'][m] for p in pages) for m in EXTRACTORS[1:]]},
    index=EXTRACTORS).round(3).to_string())
print(f'(WET has no conversion record for {len(pages) - len(wet):,} pages)')
```

Two of the counts are worth a second look. WET has no conversion record for
151 of the pages, so it is not only a cruder text of the same pages but a
different set of pages; any comparison has to join by record id and count
the missing ones. And mathematics is rare: 12 pages in 9,591, with code not
much more common at 79. Tables, by contrast, appear on one page in six. The
speeds differ by more than an order of magnitude: Resiliparse is more than
ten times faster than trafilatura, and the naive extractor several times.

#### Code, Tables and Mathematics <a id="subsec_lm_crawl_structure" name="subsec_lm_crawl_structure"></a>

How do we score an extractor without a correct answer? Labelling the main
content of thousands of pages by hand is out of reach, and using one
extractor as the reference would crown it by definition. We therefore
measure recall against strings read from the HTML alone, with no extractor
involved (`d2l.structure_recall`):

- *code recall*: the share of the lines of the page's code blocks that
  appear in the output;
- *table recall*: the share of table cells (3 to 200 characters) found in the
  output;
- *math recall*: the share of the page's TeX strings found in the output;
- *prose recall*: the share of the five-character substrings of the page's
  paragraphs (`<p>` elements of at least 100 characters outside the
  navigation, header, footer, aside and form elements) found in the output.

Recall alone rewards keeping everything, so we add a *precision proxy*: the
share of the output's characters on lines that occur in the page's content
elements (paragraphs, code, tables, headings and list items that are not
mostly links, all outside the navigation and its relatives). It is a
generous proxy. A line counts as content if it appears anywhere in the
content text, so a short menu entry such as "Home" can match by accident.
The bias favors WET and the naive extractor, which keep the most such lines,
so it can only flatter their scores.

One weakness should be stated plainly. The definitions above, the
100-character paragraph, the 200-character prose page and the content
elements behind the precision proxy, were settled while looking at pages of
this same sample. They are not held out, and another sample might have
suggested other thresholds.

<a id="crawl-metrics-def" name="crawl-metrics-def"></a>

```python
%%tab pytorch
#@save
def structure_recall(html, text):
    """Recall of a page's structural content in an extracted text: the
    share of code lines, table cells and mathematics strings found in it,
    the character-5-gram recall of the <p> text ('prose'), and a precision
    proxy, the share of the text's characters on lines found in the page's
    content elements. html is a page or its html_structure; a class absent
    from the page gives None, and an empty text recalls nothing."""
    s = html if isinstance(html, dict) else d2l.html_structure(html)
    text = text or ''
    flat, nows = d2l._ws(text), d2l._nows(text)
    out = {}
    out['code'] = (np.mean([l in flat for l in s['code']])
                   if s['code'] else None)
    for c in ('table', 'math'):
        out[c] = np.mean([x in nows for x in s[c]]) if s[c] else None
    grams = lambda t: {t[i:i + 5] for i in range(len(t) - 4)}
    P = grams(s['prose'].replace('\n', ''))
    out['prose'] = len(P & grams(nows)) / len(P) if P else None
    lines = [d2l._nows(l) for l in text.splitlines()]
    total = sum(map(len, lines))
    out['precision'] = (sum(len(l) for l in lines if l in s['content'])
                        / total if total else None)
    return {k: (None if v is None else float(v)) for k, v in out.items()}
```

The evaluation pages are chosen without consulting any extractor. We run the
language identifier of [Language Identification and Normalization](#subsec_lm_crawl_lid) on the content text
read from the HTML and keep the pages that are English with a score of at
least 0.65. Choosing them by the language of trafilatura's output, as the
corpus will later do, would drop exactly the pages on which trafilatura
returns nothing. A missing or empty output scores 0 on every measure. Many
pages come from one site and share its template, so the intervals come from
the clustered bootstrap of [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites) with the registered
domain as the cluster: a site's hundred templated pages count as one draw,
not a hundred. A class with fewer than 30 pages or 30 domains gets no
interval. Since the extractors are deterministic, the bootstrap over pages
and domains is the whole statement of noise.

<a id="crawl-recall" name="crawl-recall"></a>

```python
%%tab pytorch
ev = [p for p in pages if p['html_lang'][0] == 'en'  # language of the HTML,
      and p['html_lang'][1] >= LID_MIN]             # not of any extractor
rows = []
for p in ev:
    dom = d2l.registered_domain(p['url'])
    for m in EXTRACTORS:  # a missing or empty output recalls nothing
        rows.append(dict(id=p['id'], domain=dom, extractor=m,
                         classes=p['struct']['classes'],
                         **d2l.structure_recall(p['struct'], p['texts'][m])))
rec = pd.DataFrame(rows)
in_c0 = sum(p['c0']['drop'] is None for p in ev)
print(f'{len(ev):,} pages English by their HTML ({in_c0:,} of them in c0);\n'
      'missing or empty output, scored 0: ' + ', '.join(
          f'{m} {sum(not p["texts"][m] for p in ev)}' for m in EXTRACTORS))

def interval(values, cluster, paired=None):
    """Mean with a 95% domain-clustered interval, or None (n too small)."""
    if len(values) < 30 or len(set(cluster)) < 30:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if paired is None:
            return d2l.bootstrap_ci(values, cluster=cluster)
        return d2l.paired_bootstrap(values, paired, cluster=cluster)

recall, deltas = [], []
for c in CLASSES:
    sub = rec[rec.classes.map(lambda cl: c in cl)]
    wide = sub.pivot(index='id', columns='extractor', values=c)
    doms = sub.drop_duplicates('id').set_index('id').domain
    for m in EXTRACTORS:
        v = wide[m].dropna()
        ci = interval(v.to_numpy(), doms[v.index].to_numpy())
        recall.append(dict(cls=c, extractor=m, n=len(v),
                           domains=doms[v.index].nunique(), mean=v.mean(),
                           lo=ci.ci[0] if ci else np.nan,
                           hi=ci.ci[1] if ci else np.nan))
    for a, b in [('trafilatura', 'resiliparse'), ('naive', 'trafilatura')]:
        both = wide[[a, b]].dropna()
        d = interval(both[a].to_numpy(), doms[both.index].to_numpy(),
                     paired=both[b].to_numpy())
        deltas.append(dict(cls=c, pair=f'{a} - {b}', n=len(both),
                           diff=both[a].mean() - both[b].mean(),
                           lo=d.ci[0] if d else np.nan,
                           hi=d.ci[1] if d else np.nan,
                           p=d.p_two_sided if d else np.nan))
recall, deltas = pd.DataFrame(recall), pd.DataFrame(deltas)
full = {p['id'] for p in ev  # pages where every extractor returned text
        if all(p['texts'][m] and p['texts'][m].strip() for m in EXTRACTORS)}
prec = []
for m in EXTRACTORS:
    v = rec[(rec.extractor == m) & rec.id.isin(full)].dropna(
        subset=['precision'])
    ci = interval(v.precision.to_numpy(), v.domain.to_numpy())
    prec.append(dict(extractor=m, n=len(v), mean=ci.mean, lo=ci.ci[0],
                     hi=ci.ci[1]))
prec = pd.DataFrame(prec)

fig, axes = d2l.plt.subplots(1, 2, figsize=(9, 3.4),
                             gridspec_kw=dict(width_ratios=[2, 1]))
shown = recall.assign(lo=recall.lo.fillna(recall['mean']),  # n too small:
                      hi=recall.hi.fillna(recall['mean']))  # no interval
ticks = []
for c in CLASSES:
    r = recall[(recall.cls == c) & (recall.extractor == 'trafilatura')]
    ticks.append(f'{c} (n={r.n.iloc[0]}'
                 + (', too small)' if r.lo.isna().iloc[0] else ')'))
d2l.plot_intervals(ticks, {m: tuple(
    shown[shown.extractor == m].set_index('cls').loc[CLASSES, k].to_numpy()
    for k in ('mean', 'lo', 'hi')) for m in EXTRACTORS},
    'page class', 'recall', axes=axes[0])
d2l.plot_intervals(EXTRACTORS, {'precision proxy': (prec['mean'], prec.lo,
                                                    prec.hi)},
                   'extractor', 'precision proxy', axes=axes[1])
fig.tight_layout()
print(deltas.round(3).to_string(index=False))
```

The left panel shows recall by page class, and the extractors differ most
on tables. Resiliparse finds about 0.73 of the table cells and trafilatura
about 0.61, a paired difference of $-0.12$ with an interval from $-0.18$ to
$-0.06$. The naive extractor finds only 0.24, because cells are too short to
be blocks, as the fixture predicted. On prose the two libraries do not
differ: each recovers a little under 0.9 of the paragraph text, and the
paired interval includes 0. On code, 44 English pages are too few to
separate them. Mathematics we wanted to measure and could not, with 4
English pages from 2 domains. A general crawl is the wrong place to study
mathematical extraction; corpora such as FineMath start from pages selected
for it.

WET recalls nearly everything, since it keeps everything, and the right
panel shows what else it keeps. Its precision proxy is 0.44, against 0.60 to
0.64 for the three extractors, so more than half of WET's characters sit on
lines outside the content elements. The naive extractor is the surprise. It
keeps more paragraph text than either library, about 0.1 more, because it
has no notion of "the article" and keeps every dense paragraph, whether it
belongs to the article or not. It loses the tables, and its precision proxy
is the lowest of the three extractors. Between the two libraries the verdict
is clear for this sample: Resiliparse is at least as good as trafilatura
wherever we can tell them apart, and more than ten times faster.
Trafilatura's lead on code (0.92 against 0.82) is within the noise of 44
pages.

FineWeb's text for the same records offers a second view, and it must be
read carefully. It is not ground truth. FineWeb extracted it with
trafilatura, so agreement with it measures closeness to FineWeb's pipeline,
and an extractor that copied trafilatura's mistakes would score perfectly.
Even our trafilatura text is not FineWeb's. FineWeb ran trafilatura through
the datatrove library, whose defaults favor precision, remove repeated lines
and drop comments, while we call trafilatura with `favor_precision=False` and
its own defaults, which keep comments. FineWeb also replaced email addresses
and public IP addresses with fixed placeholders, so we mask addresses on both
sides before comparing; otherwise every scrubbed address would count as a
lost line. We join by record id, never by URL, because the same URL is
fetched again in later crawls, with different content.

<a id="crawl-fineweb-agree" name="crawl-fineweb-agree"></a>

```python
%%tab pytorch
by_id = {p['id']: p for p in pages}
in_range = fineweb[fineweb.url.isin(set(resp.url))]  # rows of the scanned part
ref, how = in_range.text[in_range.index.isin(list(by_id))], 'record id'
if len(ref) < 0.99 * len(in_range):  # fallback, a weaker match
    key = {(p['url'], p['c0']['row']['date']): p['id'] for p in pages}
    ref = pd.Series({key[(u, d)]: t for u, d, t in zip(
        in_range.url, in_range.date, in_range.text) if (u, d) in key})
    how = 'URL and date (weaker)'
joined = sorted(ref.index)  # our record ids of the pages FineWeb kept
print(f'{len(joined):,} of {len(in_range):,} FineWeb rows of this range '
      f'joined by {how}')
agree, masked = [], {}
for i in joined:
    p = by_id[i]
    cls = p['struct']['classes'] or ['none']
    for m in EXTRACTORS:  # a missing output (no WET record) is empty
        masked[i, m] = mask(p['texts'][m])
        prec_, rec_, f1 = d2l.char_ngram_f1(masked[i, m], mask(ref[i]))
        agree.append(dict(id=i, domain=d2l.registered_domain(p['url']),
                          extractor=m, cls=cls, f1=f1,
                          fineweb_only=1 - rec_, ours_only=1 - prec_))
agree = pd.DataFrame(agree)
summary = []
for m in EXTRACTORS:
    v = agree[agree.extractor == m]
    ci = interval(v.f1.to_numpy(), v.domain.to_numpy())
    summary.append(dict(extractor=m, n=len(v), f1=ci.mean, lo=ci.ci[0],
                        hi=ci.ci[1]))
summary = pd.DataFrame(summary)
print(summary.round(3).to_string(index=False))
split = (agree.explode('cls').groupby(['extractor', 'cls'])
         [['fineweb_only', 'ours_only']].mean().unstack('cls'))
print('\nshare of 5-grams only in FineWeb / only in ours, by page class:')
print(split.reindex(EXTRACTORS).round(2).to_string())
print('\nlines FineWeb kept and an extractor lost (FineWeb\'s text, ODC-By; '
      'addresses masked on both sides):')
for m in ['naive', 'resiliparse', 'trafilatura']:
    for i in joined:
        if not {'code', 'table'} & set(by_id[i]['struct']['classes']):
            continue
        out = d2l._ws(masked[i, m])
        lost = [l for l in mask(ref[i]).splitlines()
                if len(l) >= 40 and d2l._ws(l) not in out]
        if lost:
            print(textwrap.fill(f'{m}: {lost[0][:160]!r}', 96,
                                initial_indent='  ',
                                subsequent_indent='    '))
            break
print('(text: FineWeb, HuggingFaceFW/fineweb CC-MAIN-2025-05, ODC-By 1.0)')
```

All 1,002 FineWeb rows of the range join by record id. They are the pages
that FineWeb kept after all of its filters, about one HTML page in ten.
Trafilatura agrees with them best, at an F1 of 0.92; the naive extractor and
Resiliparse reach 0.76 to 0.78, and WET 0.63. The split by class says where
the disagreement lies: between a third and three fifths of WET's
five-character substrings, depending on the class, occur nowhere in
FineWeb's text, against 0.08 for trafilatura on prose pages. The lines
printed at the end are lines FineWeb kept and an extractor lost: a
row of an app's specification table, lost by both the naive extractor and
Resiliparse, and a line of an event listing, lost by our own trafilatura run.
Here is the reason never to read agreement as accuracy. Resiliparse recalled
more of the table text than trafilatura did, yet it agrees less with FineWeb,
because FineWeb's text is trafilatura's.

### Language Identification and Normalization <a id="subsec_lm_crawl_lid" name="subsec_lm_crawl_lid"></a>

Pretraining corpora are split by language before anything else, because
every later rule, from quality filters to tokenizers, is tuned per language.
The standard tool is the language identifier of fastText (Joulin and
colleagues, 2017), which comes as a model of under 1 MB for 176 languages.
It is about as simple as a classifier can be. The text is cut into words and
their character n-grams, each is mapped to an embedding (the n-grams through
a hash table of fixed size), the embeddings are averaged, and a linear layer
with a softmax gives one score per language. Word order beyond the n-grams
is ignored, which is why it is fast enough to run on billions of pages.

The score is a softmax output, and it is tempting to read it as the
probability that a page is English. It is not. It is the model's preference
for English over 175 other labels, and a page that is half navigation, half
Python or half Spanish has no correct label among the 176. FineWeb keeps a
page if its top label is English with a score of at least 0.65, and so do
we. `detect_lang` replaces newlines by spaces first, since fastText reads a
single line.

<a id="crawl-lid-def" name="crawl-lid-def"></a>

```python
%%tab pytorch
#@save
_LID_MODEL = []  # the fastText model, loaded once per process

#@save
def detect_lang(text, k=1):
    """The top k (language, score) pairs of fastText's 176-language
    identifier (lid.176.ftz) for a text; newlines become spaces first, as
    fastText reads one line."""
    if not d2l._LID_MODEL:
        import fasttext
        fasttext.FastText.eprint = lambda *args, **kwargs: None  # quiet load
        d2l._LID_MODEL.append(fasttext.load_model(
            str(d2l.download_keyed('lid.176.ftz'))))
    labels, scores = d2l._LID_MODEL[0].predict(text.replace('\n', ' '), k=k)
    return [(l.removeprefix('__label__'), min(float(s), 1.0))
            for l, s in zip(labels, scores)]
```

Common Crawl labels each WET record with the languages found by CLD2, the
compact language detector of the Chrome browser, so we can check one
identifier against another. The next cell crosses the two labels for the
eight most common languages. It then sweeps the English threshold from 0.5 to
0.9 and counts, at each value, the English documents we keep and how many of
those FineWeb kept. Three short strings at the end probe what a score is not.

<a id="crawl-lid" name="crawl-lid"></a>

```python
%%tab pytorch
lid = {p['id']: d2l.detect_lang(p['texts']['trafilatura'])[0]
       for p in pages if p['texts']['trafilatura']}
assert all(lid[p['id']][0] == p['c0']['row']['lang'] and abs(
    lid[p['id']][1] - p['c0']['row']['lang_score']) < 1e-4
           for p in pages if p['id'] in lid)  # the workers agree
cld = {i: d2l._ISO639_3TO1.get(cld2[i].split(',')[0], cld2[i].split(',')[0]
                               or 'none') for i in lid if i in cld2}
top = [l for l, _ in collections.Counter(cld.values()).most_common(8)]
conf = pd.crosstab(pd.Series([cld[i] for i in cld], name='CLD2 (WET)'),
                   pd.Series([lid[i][0] if lid[i][0] in top else 'other'
                              for i in cld], name='fastText'))
print(conf.reindex(index=top, columns=top + ['other'], fill_value=0
                   ).to_string(), '\n')
en_scores = pd.Series({i: s for i, (l, s) in lid.items() if l == 'en'})
thresholds = np.round(np.arange(0.50, 0.91, 0.05), 2)
kept_en = [(en_scores >= t).sum() for t in thresholds]
in_fw = [en_scores[en_scores >= t].index.isin(joined).sum()
         for t in thresholds]
d2l.plot(thresholds, [kept_en, in_fw], 'fastText threshold on "en"',
         'English documents', legend=['kept', 'kept and in FineWeb'],
         legend_loc='upper right')
d2l.plt.axvline(LID_MIN, color='black', linestyle='--', linewidth=0.8)
k = list(thresholds).index(LID_MIN)
print(f'at {LID_MIN}: {kept_en[k]:,} English documents, {in_fw[k]:,} '
      f'({in_fw[k] / kept_en[k]:.0%}) of them in FineWeb')
for name, s in [
        ('sentence', 'The weather was cold so we stayed inside all day.'),
        ('code comment', 'x = load(path)  # The weather was cold so we '
                         'stayed inside all day\ny = x.sum()'),
        ('code-switched', 'The weather was cold, así que nos quedamos en '
                          'casa todo el día.')]:
    print(f'{name:14s}', [(l, round(sc, 2)) for l, sc in d2l.detect_lang(
        s, k=2)])
```

The two identifiers mostly agree: the diagonal dominates for every language.
The largest disagreements are telling. On 40 pages CLD2 says Japanese and
fastText Chinese, which share many characters, and on 25 pages CLD2 says
Chinese and fastText English. On 82 pages that CLD2 calls English, fastText's
top label is a language outside the eight.

At the threshold of 0.65 we keep 3,288 English documents, and FineWeb kept
997 of them, about 30%. The rest fell to FineWeb's later stages, rules about
what a good document looks like and deduplication against the rest of the
crawl, the subjects of [Section 20.2](#sec_lm_quality_filtering) and
[Section 20.3](#sec_lm_dedup). The curve has a surprise of its own. Raising the
threshold from 0.5 to 0.8 removes 857 of our English documents, but only 14
of those FineWeb kept. A low language score tends to mark a page that the
later filters remove anyway. Only above 0.8
does the threshold start to cut pages that the full pipeline wanted.

The three strings show what a score is not. A plain English sentence scores
1.00. The same sentence as a comment in two lines of code still scores 0.98
for English: the identifier sees English words and ignores the code, and a
filter would call the snippet English prose. A sentence that switches from
English to Spanish halfway gets one label, Spanish, at 0.90. A score measures
confidence in the top label, not the share of the text written in that
language.

#### Unicode Normalization <a id="subsec_lm_crawl_unicode" name="subsec_lm_crawl_unicode"></a>

The same visible text can be different sequences of code points. The letter
é is one code point, U+00E9, or two, `e` followed by the combining acute
accent U+0301, and a page may use either. Unicode defines *normalization
forms* that map such equivalent sequences to one representative (Unicode
Standard Annex 15). NFC composes canonically equivalent sequences: é becomes
one code point, Korean jamo become syllables, and nothing on the screen
changes. NFKC goes further and also maps *compatibility* characters to plain
ones: the ligature ﬁ to `fi`, the superscript of x² to `2`, the mathematical
italic 𝑥 to `x`, full-width letters to ASCII. It reads like a cleanup, and
that is its danger. Once x² has become x2, a formula or a variable name means
something else.

Why normalize at all? Recall from [Section 8.2](13_chapter_recurrent-neural-networks.md#sec_text-sequence) that a
byte-level tokenizer sees the UTF-8 bytes of a text, not its characters. A
composed é is two bytes, `C3 A9`, and a decomposed one three, `65 CC 81`, so
two documents that look identical give different token sequences.
Bits per byte, the measure this chapter uses to compare data mixtures and
tokenizers, would then be computed over different byte counts for the same
text. The rule this book follows is short: apply NFC once, to every document,
before any tokenizer sees it, and count bytes after it. The next cell
measures what NFC and NFKC would change in the English documents of our
range.

<a id="crawl-unicode" name="crawl-unicode"></a>

```python
%%tab pytorch
en = [p for p in pages if p['c0']['drop'] is None]  # the c0 documents
docs_en = [p['texts']['trafilatura'] for p in en]
loss, changed = {}, {}
for form in ('NFC', 'NFKC'):
    changed[form] = [s for s in docs_en
                     if not unicodedata.is_normalized(form, s)]
    loss[form] = dict(  # code points: those the form maps on their own
        documents_changed=len(changed[form]),
        share=len(changed[form]) / len(docs_en),
        code_points_rewritten=sum(unicodedata.normalize(form, c) != c
                                  for s in changed[form] for c in s),
        length_change=sum(len(unicodedata.normalize(form, s)) - len(s)
                          for s in changed[form]))
print(pd.DataFrame(loss).T.round(3).to_string(), '\n')
nfkc = collections.Counter(c for s in changed['NFKC'] for c in s
                           if unicodedata.normalize('NFKC', c) != c)
print(pd.DataFrame([dict(
    code_point=f'U+{ord(c):04X} {unicodedata.name(c, "?")}',
    nfkc=repr(unicodedata.normalize('NFKC', c)), count=n,
    category=unicodedata.category(c)) for c, n in nfkc.most_common(10)]
    ).to_string(index=False), '\n')
nfc = lambda s: unicodedata.normalize('NFC', s)
assert all(nfc(nfc(s)) == nfc(s) for s in docs_en)  # NFC is idempotent
for name, ch in [('U+FFFD replacement', '�'), ('U+00A0 NBSP', '\xa0'),
                 ('U+200B zero-width space', '​'),
                 ('U+200D zero-width joiner', '‍'),
                 ('U+FEFF byte-order mark', '﻿')]:
    print(f'{name:26s} in {sum(ch in s for s in docs_en):5,} documents, '
          f'{sum(s.count(ch) for s in docs_en):7,} times')
```

NFC changes none of the 3,288 documents (and applying it twice changes
nothing, as the assertion checks): the English text of this range is
already composed. NFKC
changes 619 of them, 19%, rewriting 7,911 code points. Most of the rewrites
are harmless. No-break spaces become spaces and the ellipsis becomes three
dots. Further down the list they are not. The double prime of inches and
arc-seconds becomes two primes, ™ becomes the letters TM, and full-width
colons and commas in Chinese text become ASCII punctuation. ½ and ¼ become
digits around a fraction slash, and mathematical bold letters become plain
ones, erasing what may be the only mark of a vector. No-break spaces occur in 292
documents, and 6 documents still carry U+FFFD, decoding failures that the
charset chain did not catch. This sample has no zero-width joiners, but a
multilingual corpus does, and there they matter: in Devanagari the joiner
selects a half-form of a consonant, and in emoji it joins a family into one
symbol. A rule that strips "invisible" characters changes those texts. NFC,
and nothing else, is the normalization of this chapter.

### Personal Data, Rights and the Manifest <a id="subsec_lm_crawl_rights" name="subsec_lm_crawl_rights"></a>

A crawl holds whatever people have put on public pages: their email
addresses, phone numbers and home addresses, and, in forum threads, their
health. A corpus repeats it, and a language model can memorize and reproduce
text it has seen several times. Some of it can be removed by rule. An email
address has a fixed shape, and so has an IP address, which can identify a
household. FineWeb replaces both with placeholders, and so does `scrub_pii`,
which parses every candidate IP address and keeps private, loopback,
documentation and multicast addresses (192.168.1.1 identifies nobody). Names,
street addresses and a sentence about someone's diagnosis have no fixed
shape. No regular expression finds them, and model-based detectors find some
of them along with many false alarms. We implement what rules can do,
and it is the easy part.

<a id="crawl-pii-def" name="crawl-pii-def"></a>

```python
%%tab pytorch
#@save
PII_PATTERNS = {
    'email': re.compile(r'\b[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+'
                        r'[A-Za-z]{2,}\b'),
    'ip': re.compile(r'(?<![\w.:])(?:(?:\d{1,3}\.){3}\d{1,3}|'
                     r'(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}|'
                     r'(?:[0-9A-Fa-f]{1,4}:){1,6}:'
                     r'(?:[0-9A-Fa-f]{1,4}:){0,5}[0-9A-Fa-f]{1,4})'
                     r'(?![\w:]|\.\d)')}  # a sentence may end in a dot

#@save
def scrub_pii(text):
    """Replace email addresses by <EMAIL> and public IPv4 and IPv6
    addresses by <IP> (an address must parse; private, loopback,
    documentation and multicast ranges are kept); returns the text and
    the counts."""
    import ipaddress
    counts = {'email': 0, 'ip': 0}

    def email(m):
        counts['email'] += 1
        return '<EMAIL>'

    def ip(m):
        try:
            a = ipaddress.ip_address(m.group())
            public = a.is_global and not a.is_multicast
        except ValueError:
            return m.group()
        counts['ip'] += public
        return '<IP>' if public else m.group()

    text = d2l.PII_PATTERNS['email'].sub(email, text)
    return d2l.PII_PATTERNS['ip'].sub(ip, text), counts
```

How good are two regular expressions? The fixture below holds 60 strings with
an address and 60 without, many of the latter chosen to look like one. We
wrote it together with the rules (the case of an address at the end of a
sentence came from it), so it is a specification of what the rules match and
miss, not an estimate of their accuracy on web text. Its recall of 1.0 holds
by construction.

<a id="crawl-pii" name="crawl-pii"></a>

```python
%%tab pytorch
#@save
PII_FIXTURE = [  # (string, kind it holds: 'email', 'ip' or None)
    ('write to anna.berg@example.org for the slides', 'email'),
    ('Contact: j.smith+news@mail.example.co.uk', 'email'),
    ('send it to OPS@EXAMPLE.COM today', 'email'),
    ('reach me at li_wei99@uni-example.edu.cn', 'email'),
    ('Fragen an info@beispiel.de bitte', 'email'),
    ('(maria.garcia@correo.example.es)', 'email'),
    ('mailto:help-desk@example.net', 'email'),
    ('cc: bob@sub.domain.example.io, alice@example.ai', 'email'),
    ('Author: k.tanaka@example.jp', 'email'),
    ('reply to noreply@notifications.example.com', 'email'),
    ('email: first.last@company-example.com.', 'email'),
    ('<a href="mailto:press@example.org">press</a>', 'email'),
    ('orders: sales@shop.example.store', 'email'),
    ('my address is pat_2001@example.travel', 'email'),
    ('Ping x@example.dev if the build breaks', 'email'),
    ('Webmaster - webmaster@example.museum', 'email'),
    ('send CVs to jobs@example.careers', 'email'),
    ('Report abuse: abuse@isp.example.net', 'email'),
    ('questions -> q.and.a@forum.example.org', 'email'),
    ('Kontakt: m.mueller@firma-beispiel.at', 'email'),
    ('his email (tom.o@example.ie) was on the poster', 'email'),
    ('chair: prof.chen@cs.example.edu', 'email'),
    ('Email:support@example.com', 'email'),
    ('a.b.c.d@example.co', 'email'),
    ('Subscribe: list-request@lists.example.org', 'email'),
    ('billing@example.biz handles refunds', 'email'),
    ('user%host@example.com is an old relay form', 'email'),
    ('Send photos to editor@news.example.com.au', 'email'),
    ('Tel. 555-0100, mail: office@example.fr', 'email'),
    ('Questions? Ask ivan.petrov@example.ru', 'email'),
    ('server at 8.8.8.8 answered', 'ip'),
    ('Client IP: 203.0.114.7', 'ip'),
    ('ssh root@93.184.216.34', 'ip'),
    ('blocked 45.33.32.156 after 5 tries', 'ip'),
    ('origin=151.101.1.69;', 'ip'),
    ('ping 1.1.1.1 -c 4', 'ip'),
    ('from host 81.2.69.160 port 443', 'ip'),
    ('X-Forwarded-For: 66.249.66.1', 'ip'),
    ('the attack came from 185.220.101.4.', 'ip'),
    ('[23.45.67.89]', 'ip'),
    ('IP 104.16.132.229 resolved', 'ip'),
    ('nameserver 9.9.9.9', 'ip'),
    ('allowlist: 52.95.110.1', 'ip'),
    ('log line 17.253.144.10 - - [26/Jan/2025]', 'ip'),
    ('192.30.255.112 is listed', 'ip'),
    ('visit http://200.147.67.142/index', 'ip'),
    ('my VPS is 139.59.21.43', 'ip'),
    ('peer: 77.88.55.60', 'ip'),
    ('gateway (31.13.71.36)', 'ip'),
    ('upstream 140.82.112.3', 'ip'),
    ('AAAA 2a00:1450:4001:82a::200e', 'ip'),
    ('v6: 2606:4700:4700::1111', 'ip'),
    ('host 2620:fe::fe answers', 'ip'),
    ('2a03:2880:f12f:83:face:b00c:0:25de', 'ip'),
    ('from 2001:4860:4860::8888', 'ip'),
    ('addr 2a01:4f8:c17:1234::1', 'ip'),
    ('[2400:cb00:2048:1::c629:d7a2]', 'ip'),
    ('client 2a02:6b8::2:242 connected', 'ip'),
    ('route via 2600:1f18:6a3:4b00::12', 'ip'),
    ('ns 2001:500:2f::f', 'ip'),
    ('our router is at 192.168.1.1', None),
    ('the cluster uses 10.0.0.0/8 internally', None),
    ('localhost is 127.0.0.1', None),
    ('documentation range 192.0.2.15', None),
    ('link-local fe80::1ff:fe23:4567:890a', None),
    ('test net 198.51.100.7', None),
    ('private 172.16.254.3', None),
    ('loopback ::1 only', None),
    ('unique local fd12:3456:789a:1::1', None),
    ('example 2001:db8::ff00:42:8329', None),
    ('Upgrade to version 4.2.1.0 now', None),
    ('Changelog for 1.2.3.4 (stable)', None),
    ('build 5.15.0.91 of the kernel', None),
    ('SNMP OID 1.3.6.1.4.1.2021', None),
    ('section 3.4.1.2 of the standard', None),
    ('ISBN 978-0-306-40615-7', None),
    ('ISBN 0-306-40615-2 (paperback)', None),
    ('phone +1 555 0100 222', None),
    ('the score was 3.14.15.92 in the puzzle', None),
    ('logo@2x.png in the assets folder', None),
    ('icon@3x.webp for retina screens', None),
    ('follow @d2l_ai for updates', None),
    ('write to anna dot berg at example dot org', None),
    ('the domain example.com hosts it', None),
    ('price 1.299,00 EUR', None),
    ('coordinates 52.5200, 13.4050', None),
    ('date 2025.01.26', None),
    ('time 13:54:02', None),
    ('MAC 00:1A:2B:3C:4D:5E', None),
    ('C++ uses std::vector<int>', None),
    ('the ratio 16:9 screen', None),
    ('PEP 8 says @decorator first', None),
    ('the user name is root', None),
    ('256.300.1.2 is not an address', None),
    ('999.1.1.1 overflows', None),
    ('vector 1:2:3 notation', None),
    ('npm i pkg@1.2.3', None),
    ('git@github.com:org/repo.git', None),
    ('the hash a3f2:9c1e', None),
    ('Bible verse John 3:16', None),
    ('temperature 21.5 C', None),
    ('a.b@c', None),
    ('foo@bar', None),
    ('10.10.10.10 on the lab switch', None),
    ('the meeting is at 10.30', None),
    ('patent US 7,654,321 B2', None),
    ('IPv4 has 4.3 billion addresses', None),
    ('the CIDR 0.0.0.0/0 means everything', None),
    ('multicast 224.0.0.251 for mDNS', None),
    ('broadcast 255.255.255.255', None),
    ('shared address space 100.64.0.1', None),
    ('benchmark range 198.18.0.1', None),
    ('version v2.0.0.1-beta', None),
    ('model 7.1.2.3 of the router firmware', None),
    ('ISSN 0317-8471', None),
    ('the regex \\d+@\\w+', None),
    ('emoji :smile: in chat', None),
    ('call 0800 123 4567 for help', None),
    ('IBAN DE89 3704 0044 0532 0130 00', None),
    ('ISBN-13 978.3.16.148410.0', None)]

kinds = ['email', 'ip']
pred = [d2l.scrub_pii(s)[1] for s, _ in d2l.PII_FIXTURE]
table = []
for k in kinds:
    tp = sum(p[k] > 0 and t == k for p, (_, t) in zip(pred, d2l.PII_FIXTURE))
    fp = sum(p[k] > 0 and t != k for p, (_, t) in zip(pred, d2l.PII_FIXTURE))
    pos = sum(t == k for _, t in d2l.PII_FIXTURE)
    table.append(dict(pattern=k, positives=pos, recall=tp / pos,
                      precision=tp / max(tp + fp, 1), false_positives=fp))
print(f'{len(d2l.PII_FIXTURE)} fixture strings, '
      f'{sum(t is not None for _, t in d2l.PII_FIXTURE)} with personal data')
print(pd.DataFrame(table).round(3).to_string(index=False))
print('false positives:')
for hits, (fixture, kind) in zip(pred, d2l.PII_FIXTURE):
    if kind is None and any(hits.values()):
        print(f'  {fixture!r}')
scrub = [d2l.scrub_pii(unicodedata.normalize('NFC', p['texts']['trafilatura']))
         for p in en]
assert all(c == p['c0']['pii'] for (_, c), p in zip(scrub, en))
n_email = sum(c['email'] > 0 for _, c in scrub)
n_ip = sum(c['ip'] > 0 for _, c in scrub)
delta = sum(len(t.encode()) - len(unicodedata.normalize(
    'NFC', p['texts']['trafilatura']).encode())
            for (t, _), p in zip(scrub, en))
print(f'c0 ({len(en):,} English documents), rule matches (not checked by '
      f'hand):\n  emails in {n_email} documents, public IP addresses in '
      f'{n_ip};\n  {sum(c["email"] for _, c in scrub)} and '
      f'{sum(c["ip"] for _, c in scrub)} replaced; UTF-8 bytes changed by '
      f'{delta:+,}')
```

The false positives are the interesting output. Four numbers below 256
joined by dots parse as an address, and most such addresses are public, so
version numbers, a kernel build, the section number of a standard and a
puzzle score are all replaced. The
names `logo@2x.png` and `icon@3x.webp`, which web designers give to images
for high-resolution screens, look like email addresses, and so does the git
address `git@github.com:org/repo.git`. Every one of them is code or
documentation, exactly the text a model should learn character for
character. On the 3,288 documents the rules match emails in 173 documents
(421 replacements) and public IP addresses in 8 (27 replacements); these are
rule matches, not checked by hand. The replacements shorten the corpus by
6,625 UTF-8 bytes, one more reason to scrub before bytes are counted.

Personal data is one kind of right attached to a page; copyright and the
site's terms are others. Common Crawl is an archive. It honors `robots.txt`
when it crawls, but it grants no licence for what it stores, and a page's
being public does not make its text free to copy. Site owners have noticed.
*Consent in Crisis* (Longpre and colleagues, 2024) audited the `robots.txt`
files and terms of service behind widely used corpora. Restrictions aimed at
AI crawlers spread within a single year, most of all among the actively
maintained sites that supply much of the useful text.

Rights therefore enter a pipeline as engineering inputs, like any other
field. Each of our documents records where it came from: the WARC file, the
byte offset and length of its record, the URL and the fetch date. A licence
field, an opt-out list checked at build time and a log of removals make a
request enforceable. The Stack v2 (Lozhkov and colleagues, 2024), a corpus of
source code, records the licence of every file and removes the repositories
of developers who opt out before each release. With byte offsets in every
row, a takedown request is the deletion of one row, and the next rebuild no
longer contains the page. This book applies the same rule to itself: it
publishes no text extracted from the crawl, only pins, ids, offsets and
hashes, and the notebook rebuilds the text from Common Crawl's servers. The
crawl text it prints is FineWeb's, released by its authors under ODC-By.
None of this is legal advice; the law differs between countries and is
changing.

Everything in this section was English, and that was a choice, not a
necessity. FineWeb-2 (Penedo and colleagues, 2025) runs a pipeline of the
same shape over Common Crawl for more than a thousand languages and finds
that rules tuned for English fail elsewhere. Its language identifier covers
far more languages than fastText's 176, its thresholds are set per language
from the distribution of scores, and its filters and deduplication are
adjusted per language as well. Its per-language pages return in
[Section 20.6](#sec_lm_tokenizers), where one tokenizer meets ten languages.

#### The Manifest <a id="subsec_lm_crawl_manifest" name="subsec_lm_crawl_manifest"></a>

Every number in this section came from a decision: which bytes, which
charset, which extractor at which version, which threshold. A corpus that
does not record its decisions cannot be rebuilt, audited or corrected after a
takedown. We record them at two levels. Each document is a `d2l.Doc` holding
its text, id, URL, date, language and score, its source (`src`: the WARC
file, offset and length) and a log of what was done to it. The corpus as a
whole is described by a *manifest*, a JSON file in the schema
`d2l-corpus/1` ([Table: The corpus manifest, schema `d2l-corpus/1`](#tab_lm_crawl_manifest_schema)), which the rest of
the chapter extends: filters in [Section 20.2](#sec_lm_quality_filtering),
deduplication in [Section 20.3](#sec_lm_dedup), and the tokenizer, shard format and
splits in [Section 20.6](#sec_lm_tokenizers).

The corpus manifest, schema `d2l-corpus/1`. This section fills the sources and four stages; later sections add stages and the last three fields.

<a id="tab_lm_crawl_manifest_schema" name="tab_lm_crawl_manifest_schema"></a>

| field | holds | example in this section |
|:--|:--|:--|
| `schema`, `name` | the schema version and the corpus name | `d2l-corpus/1`, `c0` |
| `sources[]` | `id`, `uri`, `revision` (a content hash or commit), `license`, `n_docs`, `bytes` | the WARC file, its SHA-256, 9,731 responses, 268,435,456 bytes |
| `stages[]` | `name`, `impl`, `version`, `params`, `n_in`, `n_out`, `drops` (reason: count), `in_hash`, `out_hash`, `tokens_out` | `extract` with trafilatura 2.1.0; `lang_id` with `min_score` 0.65 |
| `tokenizer` | file, SHA-256, vocabulary size, special tokens | empty until [Section 20.6](#sec_lm_tokenizers) |
| `format` | token dtype, end-of-document id, byte order | empty until [Section 20.6](#sec_lm_tokenizers) |
| `splits` | per split: documents, tokens and shard files with their hashes | empty until [Section 20.6](#sec_lm_tokenizers) |

The documents are written as gzip-compressed JSON lines with sorted keys and
no time stamp in the gzip header, so equal documents give equal bytes.

<a id="crawl-doc-def" name="crawl-doc-def"></a>

```python
%%tab pytorch
#@save
Doc = collections.namedtuple(
    'Doc', 'id url date text lang lang_score src log flags')

#@save
def write_docs(path, docs):
    """Write documents (Doc or dicts with Doc's fields) as gzip-compressed
    JSON lines, keys sorted and no time stamp in the gzip header, so equal
    documents give equal bytes."""
    with open(path, 'wb') as raw, gzip.GzipFile(
            filename='', mode='wb', fileobj=raw, mtime=0) as f:
        for d in docs:
            row = d._asdict() if hasattr(d, '_asdict') else dict(d)
            f.write((json.dumps(row, ensure_ascii=False, sort_keys=True)
                     + '\n').encode('utf-8'))

#@save
def read_docs(path):
    """The documents of a file written by write_docs, as a list of Doc
    (fields missing from a row are None)."""
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    return [d2l.Doc(**{k: r.get(k) for k in d2l.Doc._fields}) for r in rows]

#@save
def docs_hash(docs):
    """SHA-256 over the sorted (id, SHA-256 of the text) pairs: the content
    of a document set, independent of its order. Takes Doc-like objects,
    dicts or (id, text) pairs."""
    def pair(d):
        if isinstance(d, dict):
            return d['id'], d['text']
        if hasattr(d, 'text'):
            return d.id, d.text
        return d[0], d[1]
    keys = sorted((str(i), hashlib.sha256((t or '').encode('utf-8'))
                   .hexdigest()) for i, t in map(pair, docs))
    h = hashlib.sha256()
    for i, t in keys:
        h.update(f'{i}\t{t}\n'.encode('utf-8'))
    return h.hexdigest()
```

Two rules make a manifest checkable. First, every stage balances: each
document that enters either leaves or is charged to exactly one reason for
dropping it,

$$n\_\textrm{in} = n\_\textrm{out} + \sum\_r \textrm{drops}\_r,$$

and a document that several rules would drop is charged to the first of them
in the stage's order. The order is therefore a parameter of the stage, since
it changes the counts. Second, the manifest has one canonical byte form:
sorted keys, no spaces, floats rounded to four decimals, no time stamps and
no absolute paths. Its SHA-256 then names the corpus, and two builds that
made the same decisions produce the same hash on any machine. A time stamp or
a path such as `/home/user/data` would make every build unique and the hash
useless, which is why `canonical_json` refuses absolute paths. The content of
a set of documents has a hash of its own, `docs_hash`: the SHA-256 over the
sorted pairs of document id and text hash. It ignores the order of the
documents and changes with any byte of any text.

<a id="crawl-manifest-def" name="crawl-manifest-def"></a>

```python
%%tab pytorch
#@save
class CorpusManifest:
    """The provenance of a corpus (schema d2l-corpus/1): its sources, the
    stages that turned them into documents, and, once tokenized, the
    tokenizer, the shard format and the splits. Each stage satisfies
    n_in == n_out + sum(drops), a document being charged to the first rule
    that drops it. The canonical JSON has sorted keys, no spaces, floats
    rounded to 4 decimals and no absolute paths; sha256() hashes it."""
    SCHEMA = 'd2l-corpus/1'

    def __init__(self, name, sources=None, stages=None, tokenizer=None,
                 format=None, splits=None):
        self.name, self.tokenizer, self.format = name, tokenizer, format
        self.sources, self.stages = list(sources or []), list(stages or [])
        self.splits = splits

    def add_source(self, id, uri, revision=None, license=None, n_docs=None,
                   bytes=None, **extra):
        self.sources.append(dict(id=id, uri=uri, revision=revision,
                                 license=license, n_docs=n_docs,
                                 bytes=bytes, **extra))
        return self

    def add_stage(self, name, params, n_in, n_out, drops, in_hash, out_hash,
                  *, impl=None, version=None, tokens_out=None):
        drops = {str(k): int(v) for k, v in (drops or {}).items()}
        if n_in != n_out + sum(drops.values()):
            raise ValueError(f'stage {name}: n_in {n_in} != n_out {n_out} '
                             f'+ drops {sum(drops.values())}')
        self.stages.append(dict(
            name=name, impl=impl, version=version, params=params,
            n_in=int(n_in), n_out=int(n_out), tokens_out=tokens_out,
            drops=drops, in_hash=in_hash, out_hash=out_hash))
        return self

    def to_dict(self):
        return dict(schema=self.SCHEMA, name=self.name, sources=self.sources,
                    stages=self.stages, tokenizer=self.tokenizer,
                    format=self.format, splits=self.splits)

    def canonical_json(self):
        def clean(x, where):
            if isinstance(x, float):
                if x != x or x in (float('inf'), float('-inf')):
                    raise ValueError(f'{where}: {x} has no JSON form')
                return round(x, 4)
            if isinstance(x, (np.integer, np.floating, np.bool_)):
                return clean(x.item(), where)
            if isinstance(x, str) and (x.startswith('/') or
                                       re.match(r'[A-Za-z]:\\', x)):
                raise ValueError(f'{where}: absolute path {x!r}')
            if isinstance(x, dict):
                return {str(k): clean(v, f'{where}.{k}')
                        for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [clean(v, f'{where}[{i}]') for i, v in enumerate(x)]
            return x
        return json.dumps(clean(self.to_dict(), 'manifest'), sort_keys=True,
                          separators=(',', ':'), ensure_ascii=False)

    def sha256(self):
        return hashlib.sha256(self.canonical_json().encode('utf-8')
                              ).hexdigest()

    def save(self, path):
        """Write the canonical JSON, so the file's SHA-256 is sha256()."""
        with open(path, 'wb') as f:
            f.write(self.canonical_json().encode('utf-8'))
        return path

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        if d.get('schema') != cls.SCHEMA:
            raise ValueError(f'{path}: schema {d.get("schema")!r}, '
                             f'expected {cls.SCHEMA}')
        return cls(d['name'], d.get('sources'), d.get('stages'),
                   d.get('tokenizer'), d.get('format'), d.get('splits'))

    def to_card(self):
        """A Markdown dataset card generated from the manifest alone."""
        lines = [f'# Dataset card: {self.name}', '',
                 f'Schema `{self.SCHEMA}`, manifest SHA-256 '
                 f'`{self.sha256()[:16]}…`.', '', '## Sources', '',
                 '| id | uri | revision | license | documents | bytes |',
                 '|---|---|---|---|---|---|']
        for s in self.sources:
            lines.append('| ' + ' | '.join(str(s.get(k, '')) for k in (
                'id', 'uri', 'revision', 'license', 'n_docs', 'bytes')) + ' |')
        lines += ['', '## Processing stages', '',
                  '| stage | implementation | in | out | dropped (reason: count) |',
                  '|---|---|---|---|---|']
        for s in self.stages:
            impl = ' '.join(str(v) for v in (s.get('impl'), s.get('version'))
                            if v)
            drops = ', '.join(f'{k}: {v}' for k, v in s['drops'].items()
                              ) or '—'
            lines.append(f'| {s["name"]} | {impl or "—"} | {s["n_in"]} | '
                         f'{s["n_out"]} | {drops} |')
        if self.tokenizer:
            lines += ['', '## Tokenizer', '', '```',
                      json.dumps(self.tokenizer, sort_keys=True), '```']
        if self.format:
            lines += ['', '## Format', '', '```',
                      json.dumps(self.format, sort_keys=True), '```']
        if self.splits:
            lines += ['', '## Splits', '', '| split | documents | tokens | shards |',
                      '|---|---|---|---|']
            for k, v in sorted(self.splits.items()):
                lines.append(f'| {k} | {v.get("n_docs")} | {v.get("n_tokens")}'
                             f' | {len(v.get("shards", []))} |')
        return '\n'.join(lines) + '\n'
```

We now write the manifest of *c0*, the chapter's first corpus: the English
documents of the range after extraction with trafilatura (FineWeb's
extractor), language identification at FineWeb's threshold, NFC and the
scrubbing of addresses. The cell then tests the hashes. The manifest must
survive a save and a load, and the document hash must survive a permutation
of the documents and change when one character of one document changes.

<a id="crawl-c0" name="crawl-c0"></a>

```python
%%tab pytorch
with open(d2l.download_keyed('lm-cc-warc-256m-v1')) as f:
    pin = json.load(f)
resp = index[index.type == 'response']
c0 = {p['id']: p['c0'] for p in pages}
empty = [i for i, o in c0.items() if o['drop'] == 'empty']
nonempty = [p for p in pages if c0[p['id']]['drop'] != 'empty']
kept = [p for p in nonempty if c0[p['id']]['drop'] is None]
raw = lambda ps: [(p['id'], p['texts']['trafilatura']) for p in ps]
nfc_docs = [(p['id'], unicodedata.normalize('NFC', p['texts']['trafilatura']))
            for p in kept]
docs = [d2l.Doc(o['row']['id'], o['row']['url'], o['row']['date'], o['text'],
                o['row']['lang'], o['row']['lang_score'], o['row']['src'],
                o['row']['log'], None) for o in (c0[p['id']] for p in kept)]
m = d2l.CorpusManifest('c0')
m.add_source('cc-main-2025-05-00000', pin['warc']['url'],
             revision=pin['warc']['sha256'], n_docs=len(resp),
             bytes=CRAWL_MIB * 2**20, license='none granted (Common Crawl '
             'terms of use); text not redistributed')
m.add_stage('extract', dict(rules=['not_200', 'not_html', 'empty'],
                            charset_chain=['header', 'meta', 'detector',
                                           'fallback'],
                            include_tables=True, favor_precision=False,
                            versions={k: importlib.metadata.version(k) for k in
                                      ('lxml', 'justext', 'charset-normalizer')}),
            len(resp), len(nonempty), dict(
                not_200=int((resp.status != 200).sum()),
                not_html=int(((resp.status == 200) &
                              (resp.mime != 'text/html')).sum()),
                empty=len(empty)), pin['warc']['sha256'],
            d2l.docs_hash(raw(nonempty)), impl='trafilatura',
            version=importlib.metadata.version('trafilatura'))
m.add_stage('lang_id', dict(rules=['not_en', 'low_score'], label='en',
                            min_score=LID_MIN, model='lid.176.ftz',
                            model_sha1=d2l.DATA_HUB['lid.176.ftz'][1]),
            len(nonempty), len(kept), collections.Counter(
                c0[p['id']]['drop'] for p in nonempty if c0[p['id']]['drop']),
            d2l.docs_hash(raw(nonempty)), d2l.docs_hash(raw(kept)),
            impl='fasttext',
            version=importlib.metadata.version('fasttext-numpy2-wheel'))
m.add_stage('nfc', dict(form='NFC'), len(kept), len(kept), {},
            d2l.docs_hash(raw(kept)), d2l.docs_hash(nfc_docs),
            impl='unicodedata', version=unicodedata.unidata_version)
m.add_stage('pii', dict(patterns=sorted(d2l.PII_PATTERNS),
                        replace=dict(email='<EMAIL>', ip='<IP>')),
            len(kept), len(docs), {}, d2l.docs_hash(nfc_docs),
            d2l.docs_hash(docs), impl='d2l.scrub_pii')
print(pd.DataFrame([dict(stage=s['name'], n_in=s['n_in'], n_out=s['n_out'],
                         dropped=', '.join(f'{k} {v:,}' for k, v in
                                           s['drops'].items()) or '-')
                    for s in m.stages]).to_string(index=False))

cache = os.path.join('..', 'data', 'lm', 'c0')
os.makedirs(cache, exist_ok=True)
m.save(os.path.join(cache, 'c0-manifest.json'))
again = d2l.CorpusManifest.load(os.path.join(cache, 'c0-manifest.json'))
order = np.random.default_rng(0).permutation(len(docs))
last = docs[1].text[-1]
edited = docs[:1] + [docs[1]._replace(  # one character changed
    text=docs[1].text[:-1] + ('#' if last != '#' else '%'))] + docs[2:]
print(f'manifest {m.sha256()[:16]}…, after save and load '
      f'{again.sha256()[:16]}…;\ndocs_hash {d2l.docs_hash(docs)[:16]}…, '
      f'permuted {d2l.docs_hash([docs[i] for i in order])[:16]}…, '
      f'one byte edited {d2l.docs_hash(edited)[:16]}…')
assert again.sha256() == m.sha256()
assert d2l.docs_hash([docs[i] for i in order]) == d2l.docs_hash(docs)
assert d2l.docs_hash(edited) != d2l.docs_hash(docs)

rows = [c0[p['id']]['row'] for p in kept]  # WARC order, no text
C0_KEY, C0_FILE = ARTIFACTS['c0']
if 'c0' in RERUN:
    d2l.lm_save_rerun(C0_FILE, lambda f: d2l.write_docs(f, rows))
else:
    with gzip.open(d2l.lm_artifact(C0_KEY), 'rt', encoding='utf-8') as f:
        reg = [json.loads(line) for line in f]
    same = [(r['id'], r['text_sha256']) for r in reg] == [
        (r['id'], r['text_sha256']) for r in rows]
    print(f'against {C0_KEY}: {len(reg):,} registered rows, {len(rows):,} '
          f'now; ids and text hashes {"identical" if same else "DIFFER"}')
    assert same
```

The funnel is steep. Of 9,731 responses, 9,286 yield text (140 are not HTML
and 305 give empty output), and 3,288 of those are English at a score of at
least 0.65: 5,448 have another top language and 550 score too low. Nearly
three in five pages with text are in another language. NFC and the
scrubber drop nothing; they only rewrite. Note that c0 is not the set of
pages on which we compared extractors. c0 follows FineWeb's rule, the
language of trafilatura's text, while the comparison chose pages by the
language of their HTML; 2,810 pages are in both.

The registered artifact `lm-c0-docs-v1` holds one row per c0 document with
everything except the text: id, URL, date, source offsets, charset, language
and score, extractor and version, character count, text hash and log.
`rebuild_c0` turns the rows back into documents. It reads each record from
the verified range by offset and length, runs the recorded stages again, and
keeps a document only if its text hashes to the recorded value. A document
that hashes differently, because a newer trafilatura extracts one more line,
say, goes into `.mismatches` and is reported, never kept.

<a id="crawl-rebuild-def" name="crawl-rebuild-def"></a>

```python
%%tab pytorch
#@save
def rebuild_c0(manifest='lm-c0-docs-v1', warc_path=None, *, cache_dir=None,
               workers=None):
    """Rebuild the c0 documents from their manifest rows (a DATA_HUB key or
    a path): each record is read from the verified WARC range by offset
    and length and passed through the recorded stages again. A document is
    kept only if its text hashes to the recorded text_sha256; the others
    are listed in .mismatches (extractor drift), never kept. The texts are
    written to cache_dir (default ../data/lm/c0), never uploaded."""
    import concurrent.futures
    import multiprocessing
    import pathlib
    path = (d2l.download_keyed(manifest) if manifest in d2l.DATA_HUB
            else manifest)
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    warc_path = str(warc_path or d2l.fetch_warc_range())
    d2l.download_keyed('lid.176.ftz')  # once, before the workers
    with concurrent.futures.ProcessPoolExecutor(
            workers or min(8, os.cpu_count()),
            mp_context=multiprocessing.get_context('spawn')) as ex:
        outs = list(ex.map(d2l._c0_rebuild_one,
                           [(warc_path, r) for r in rows], chunksize=200))
    docs = d2l.DocList()
    docs.mismatches = []
    for row, out in zip(rows, outs):
        got = out['row']
        if out['drop'] or got['text_sha256'] != row['text_sha256']:
            docs.mismatches.append(dict(
                id=row['id'], drop=out['drop'], recorded=row['text_sha256'],
                rebuilt=got['text_sha256'],
                versions=(row['extractor_version'],
                          got['extractor_version'])))
        else:
            docs.append(d2l.Doc(row['id'], row['url'], row['date'],
                                out['text'], row['lang'], row['lang_score'],
                                row['src'], row['log'], None))
    cache = pathlib.Path(cache_dir or os.path.join('..', 'data', 'lm', 'c0'))
    cache.mkdir(parents=True, exist_ok=True)
    d2l.write_docs(cache / 'c0-docs.jsonl.gz', docs)
    return docs
```

<a id="crawl-rebuild" name="crawl-rebuild"></a>

```python
%%tab pytorch
rebuilt = d2l.rebuild_c0(d2l.lm_artifact(
    C0_KEY, C0_FILE if 'c0' in RERUN else None), path, workers=N_WORKERS)
print(f'{len(rebuilt):,} documents rebuilt from the rows and the pinned '
      f'range, {len(rebuilt.mismatches)} mismatches;\ndocs_hash '
      f'{d2l.docs_hash(rebuilt)[:16]}… (manifest out_hash '
      f'{m.stages[-1]["out_hash"][:16]}…)')
for x in rebuilt.mismatches[:5]:
    print('  mismatch:', x)
assert not rebuilt.mismatches
assert d2l.docs_hash(rebuilt) == m.stages[-1]['out_hash']
```

All 3,288 documents come back, with no mismatch and the manifest's output
hash. Deleting a row from the manifest removes the page from every later
build, and that is the whole takedown procedure.

*Datasheets for Datasets* (Gebru et al., 2021) asks
every dataset to answer questions about its motivation, composition,
collection, preprocessing, uses, distribution and maintenance. Some of the
answers are already in the manifest, and `to_card` writes them out as a
Markdown dataset card in the format of the Hugging Face Hub.

<a id="crawl-card" name="crawl-card"></a>

```python
%%tab pytorch
print(m.to_card())
```

The card states the source, its licence status, every stage with its
implementation and version, and every drop count. It cannot say why the
corpus exists, whose writing is in it, what it should not be used for, or
who answers a takedown request. A manifest records what was done, not why or
for whom, and those parts of a datasheet have to be written by a person.
Audits of released corpora, such as Dodge and colleagues' study of C4
(2021), show how much of that only reading the documents reveals.

The last cell gathers every value this section reports and compares it with
the registered copy, `lm-data-crawl-results-v1`. Every step is deterministic
given the pins, so the comparison expects equality, and a package update
that changes a single count fails here.

<a id="crawl-results" name="crawl-results"></a>

```python
%%tab pytorch
def rounded(x):
    """Floats to 4 decimals, numpy scalars to Python, NaN to None."""
    if isinstance(x, dict):
        return {str(k): rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    if isinstance(x, (np.integer, np.floating)):
        x = x.item()
    if isinstance(x, float):
        return None if x != x else round(x, 4)
    return x

results = rounded(dict(
    crawl_mib=CRAWL_MIB, lid_min=LID_MIN, records=stats,
    c0_manifest=m.to_dict(), recall=recall.to_dict('records'),
    paired=deltas.to_dict('records'), precision=prec.to_dict('records'),
    evaluation=dict(pages=len(ev), in_c0=in_c0, precision_pages=len(full)),
    fineweb=dict(joined=len(joined), rows=len(in_range), how=how,
                 f1=summary.to_dict('records')),
    lid=dict(thresholds=thresholds.tolist(), kept=kept_en, in_fineweb=in_fw,
             confusion=conf.reindex(index=top, columns=top + ['other'],
                                    fill_value=0).to_dict()),
    unicode=loss, pii=table))
blob = json.dumps(results, sort_keys=True, indent=1).encode('utf-8')
R_KEY, R_FILE = ARTIFACTS['crawl-results']
if 'crawl-results' in RERUN:
    d2l.lm_save_rerun(R_FILE, lambda f: pathlib.Path(f).write_bytes(blob))
else:
    with open(d2l.lm_artifact(R_KEY)) as f:
        reg = json.load(f)
    a = d2l.json_agreement(results, reg)
    same = reg['c0_manifest'] == results['c0_manifest']
    print(f'against {R_KEY}: {a["equal"]}/{a["values"]} values equal,\n'
          f'  largest numeric difference {a["max_diff"]:.2g}; manifest '
          f'{"identical" if same else "DIFFERS"}')
    assert same and a['equal'] == a['values']  # deterministic given the pins
P_KEY, P_FILE = ARTIFACTS['pin']
if 'pin' in RERUN:  # a consistency check, not a new pin: fetch_warc_range
    # verifies the bytes against the registered pin's block hashes, so this
    # reproduces that pin or fails; a pin for another range starts from
    # d2l._cc_pin on a download that nothing has verified yet
    new_pin = d2l._cc_pin_bytes(d2l._cc_pin(
        d2l.fetch_warc_range(), d2l.fetch_warc_range(which='wet')))
    d2l.lm_save_rerun(P_FILE, lambda f: pathlib.Path(f).write_bytes(new_pin))
    with open(d2l.download_keyed(P_KEY), 'rb') as f:
        same = f.read() == new_pin
    print(f'pin {"identical to" if same else "DIFFERS from"} {P_KEY}')
```

All values agree. The 3,288 documents of c0 are English, decoded, normalized,
scrubbed and documented, and seven in ten of them are absent from FineWeb,
which started from the same file with the same extractor and threshold. Its
later stages removed them by judging what a good document is. What should
"good" mean once the text is clean, and who checks what such a judgment
throws away? [Section 20.2](#sec_lm_quality_filtering) takes up quality.

### Summary <a id="summary" name="summary"></a>

A web page is mostly not its content, and the extractor that turns its HTML
into text decides what a model trained on it can ever learn. Because Common
Crawl compresses each WARC record on its own, a byte range is a valid sample
and a corpus can be published as pins and hashes instead of text. On 256 MiB
of one archive file the extractors differed most on tables: Resiliparse
found about 0.73 of the cells, trafilatura about 0.61 and our link-density
extractor 0.24. Agreement with FineWeb measures closeness to its trafilatura
pipeline, not accuracy. A language score is a preference among 176 labels,
not the probability that a text is English. NFC is the one safe
normalization, and the rules that remove email and IP addresses also remove
version numbers. A manifest whose stages balance and whose canonical form
has a hash makes the 3,288 documents of c0 rebuildable, auditable and
removable row by row.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_lm_crawl-prefix" name="ex_lm_crawl-prefix"></a>**Prefixes of archives.**
    1. Explain why a prefix of a WARC file can be parsed record by record
       without the rest of the file, why the last record of a `Range`
       request must be dropped, and why neither holds for a prefix of a
       `.tar.gz` file.
    1. [code] The first 4 MiB of the range held about 71 responses per MiB,
       the whole range 38. Count the responses in each 16 MiB block of the
       `index` table. Is the density stable after the first block? What
       does your answer imply for the estimate of 41,000 responses in the
       whole file, and how would you test it without downloading the file?

1. <a id="ex_lm_crawl-normalize" name="ex_lm_crawl-normalize"></a>**What normalization changes.** For each of `ﬁ` (U+FB01), `x²`, `é`
   written as `e` followed by U+0301, `𝑥` (U+1D465) and the zero-width
   joiner in `क्‍ष`, say whether NFC, NFKC, both or neither change it, and
   check your answers with `unicodedata`. For each change made only by
   NFKC, give one text in which it changes the meaning.

1. <a id="ex_lm_crawl-rule-order" name="ex_lm_crawl-rule-order"></a>**The order of the rules.** A stage drops documents by the ordered rules
   $R\_1, \ldots, R\_m$, and a document is charged to the first rule that
   fires. Rule $R\_j$ fires on a document with probability $p\_j$,
   independently of the others, and costs $c\_j$ to evaluate; evaluation stops
   at the first rule that fires.
    1. Show that the expected fraction charged to $R\_j$ is
       $p\_j \prod\_{i\lt j}(1 - p\_i)$, so the drop counts of the manifest depend
       on the order, while $n\_\textrm{out}$ does not.
    1. Show that the expected cost per document is smallest when the rules
       are sorted by increasing $c\_j / p\_j$. (Hint: swap two adjacent rules.)
    1. [code] The `lang_id` stage charges `not_en` (the top label is not
       English) before `low_score` (the top label's score is below 0.65,
       whatever the label). Write the two counts of the other order in
       terms of the funnel's 5,448 and 550 and one number that the funnel
       does not give. Name that number and compute it from the c0 rows of
       `pages`, which record every page's top label and score.

1. <a id="ex_lm_crawl-lid-threshold" name="ex_lm_crawl-lid-threshold"></a>**A threshold for purity.** ● A corpus holds $N\_\ell$ documents in each
   language $\ell$. An identifier gives an English document the label `en`
   with probability $a$ and a score at least $t$ with probability $F\_1(t)$,
   decreasing in $t$; a document in language $\ell \neq$ English is labelled
   `en` with probability $e\_\ell$ and then scores at least $t$ with
   probability $F\_\ell(t)$.
    1. Write the expected numbers of English and non-English documents kept
       at threshold $t$, and the purity of the kept set.
    1. Find the threshold that keeps the most English documents subject to a
       purity of at least $1 - \epsilon$, and show that it is the smallest
       $t$ at which the purity constraint holds when the purity increases
       with $t$.
    1. Take $N\_\textrm{en} = 3{,}800$ and 5,500 other documents, $a = 0.97$,
       $e\_\ell = 0.01$ for all other languages, $F\_1(t) = 1 - t^4$ and
       $F\_\ell(t) = 1 - t$. Compute the best threshold for $\epsilon = 0.01$
       and compare it with 0.65.

1. <a id="ex_lm_crawl-docs-hash" name="ex_lm_crawl-docs-hash"></a>**What the document hash detects.** `docs_hash` hashes the sorted pairs
   of id and text hash.
    1. Show that it does not depend on the order of the documents and that
       it changes when one byte of one text changes, and check both on c0.
    1. What happens when two documents share an id, or when a document is
       duplicated? Would the exclusive or of per-document hashes, which is
       also independent of order, detect a duplicated document?
    1. Construct a change to the corpus that leaves `docs_hash` unchanged but
       changes what a tokenizer reads. What must the manifest record
       besides the hash to rule it out?

1. <a id="ex_lm_crawl-fineweb-settings" name="ex_lm_crawl-fineweb-settings"></a>[code] **FineWeb's settings.** Our trafilatura text agrees with FineWeb's
   at an F1 of 0.92, and the text blamed the gap on settings. Predict how
   the F1, the table recall and the precision proxy change, then rerun
   trafilatura on the 1,002 joined pages with datatrove's settings
   (`favor_precision=True`, `deduplicate=True`, `include_comments=False`)
   and measure them with domain-clustered intervals. Which part of the gap
   remains, and what could explain it?

1. <a id="ex_lm_crawl-hand-labels" name="ex_lm_crawl-hand-labels"></a>[code] **Loss on one class, by hand.** Pick one page class (tables, code,
   or a class of your own such as recipes or forum threads) and draw 20
   pages of it from the range at random. For each page, mark by hand which
   parts of the rendered page are content, and measure each extractor's
   recall and precision against your labels. Do your labels agree with the
   automatic measures of this section? Where they disagree, which measure is
   wrong?

1. <a id="ex_lm_crawl-card" name="ex_lm_crawl-card"></a>[extended] **A card from the manifest alone.** Write a full dataset card
   for c0 in the order of *Datasheets for Datasets*, using only the manifest
   and the c0 rows. List every question of the datasheet that you could not
   answer, and for each say what would have to be added to the manifest, or
   which documents someone would have to read, to answer it.

## Quality Filtering <a id="sec_lm_quality_filtering" name="sec_lm_quality_filtering"></a>

The previous section turned a quarter of one Common Crawl archive file into
3,288 English documents and ended on a puzzle: about seven in ten of them are
not in FineWeb, although FineWeb was built from the same file. Something
judged them not worth keeping. Anyone who has looked through a crawl will not
need convincing that such a judgment is necessary. Next to manuals and news
articles sit product catalogues, lists of links, pages of keywords written for
search engines, articles run through a program that swaps words for synonyms,
and advertisements for love spells. A model trained on all of it learns all of
it.

Two kinds of filter make the judgment. The older kind is a set of rules,
written by people who had read many bad pages: too few words, too many
repeated lines, too few lines that end in a full stop. The newer kind is a
classifier. A large language model reads a sample of a few hundred thousand
pages and scores each one under a written rubric, a small model learns to
predict the score, and a threshold on the prediction decides for the billions
of pages that no large model will ever read. FineWeb-Edu
(Penedo et al., 2024) was built this way, with a rubric
that asks how useful a page would be for teaching at school. Other open
corpora of the same years also select with a cheap classifier, though not
always one trained on a large model's scores: DCLM's learns to tell
instruction data from random web pages, and Nemotron-CC combines several.

Both kinds of filter remove most of the web, and both apply a definition of
quality that somebody wrote down. The rules define it by surface statistics.
The classifier inherits it from a rubric and from the model that applied the
rubric, that model's taste included. The two pages printed below show both
definitions at work. One advertises "death spells" and passes every rule we
implement. The other is a software company's guide to hiring engineers, plain
and informative, and our classifier removes it. Faced with the second page,
the natural instinct is to adjust the threshold. The better question is what
the filter means by quality, and whose pages it removes.

This section builds both kinds of filter, trains a classifier on labels
written by Qwen3.8-27B, chooses its threshold, and audits what it removes by
country, kind of site and language. It ends where the audit points: a filter
keeps what its annotator likes, and only training runs, of the kind that
[Section 20.4](#sec_lm_data_mixtures) sets up, can say whether that is what a model
needs.

<a id="quality-filtering-imports" name="quality-filtering-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="quality-filtering-extras" name="quality-filtering-extras"></a>

```python
%%tab pytorch
import collections
import concurrent.futures
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import pathlib
import re
import textwrap
import time
import zlib
import pandas as pd
import transformers
from sentence_transformers import SentenceTransformer
```

Most of what this notebook computes is cheap: the rules run on eight CPU
processes, a 0.6B-parameter model scores perplexity, an embedder encodes the
crawl documents, and linear classifiers train in seconds, so a build takes a
few minutes on one GPU. Two steps are expensive, and a build reads their
results from registered files: labelling 22,000 documents with Qwen3.8-27B
took about an hour on four GPUs, and the review of 200 removed documents a few
minutes more. The vectors of the labelled documents and of the audit stream
are registered too, with the released FineWeb-Edu classifier's scores.
Without a GPU the notebook reads every registered result and scores
perplexity on a small sample only. Setting `D2L_RERUN` to names from `ARTIFACTS` regenerates those files under
new names, and the last cell compares whatever this run computed with the
registered results.

<a id="quality-filtering-config" name="quality-filtering-config"></a>

```python
%%tab pytorch
def say(*args, sep=' '):
    """print, each line wrapped to the page's 100 columns."""
    print('\n'.join(l if len(l) <= 100 else textwrap.fill(
        l, 100, subsequent_indent='    ', break_long_words=False,
        break_on_hyphens=False) for l in sep.join(map(str, args)).split('\n')))

LABELLER = d2l.EDU_LABELLER_LOCAL['model']  # the rubric's scores (vLLM)
EMBEDDER = 'Qwen/Qwen3-Embedding-0.6B'
PPL_MODEL = 'Qwen/Qwen3-0.6B-Base'   # the perplexity filter's reference
RELEASED = 'HuggingFaceFW/fineweb-edu-classifier'
MAX_LEN = 512             # tokens of a document that every model reads
THRESH_LABEL = 3          # "educational": a score of 3 or more
SCORE_PREFIX = 'Educational score: '  # the labeller's own spacing (pilot)
EXTRA_SPACE = True  # also count a second space before the digit
LABEL_CONCURRENCY = 1  # requests in flight per labeller server: see below
JUDGE_MAX_TOKENS = 12_000  # the review's reasoning judge: no thinking cap
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: registered labels, vectors and scores
DTYPE = torch.bfloat16 if GPU else torch.float32
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'edu-label-pilot': ('lm-edu-annot-22k-v1', 'edu-label-pilot.parquet'),
    'edu-label-0': ('lm-edu-annot-22k-v1', 'edu-label-0.parquet'),
    'edu-label-1': ('lm-edu-annot-22k-v1', 'edu-label-1.parquet'),
    'quality-emb': ('lm-data-emb-qwen3emb-v1', 'lm-data-emb-qwen3emb-v1.npz'),
    'quality-results': ('lm-data-quality-results-v1',
                        'lm-data-quality-results-v1.json'),
    'quality-flags': ('lm-c1-docs-v1', 'lm-c1-docs-v1.jsonl.gz'),
    'removal-labels': ('lm-data-removal-labels-v1',
                       'lm-data-removal-labels-v1.jsonl')}
RERUN = d2l.lm_rerun(ARTIFACTS)
GPU_NAMES = {'edu-label-pilot', 'edu-label-0', 'edu-label-1', 'quality-emb',
             'removal-labels'}
assert GPU or not RERUN & GPU_NAMES, 'these regenerations need a GPU'
RERUN_DIR = os.path.join('..', 'data', 'lm', 'rerun')
R = {}  # what this run measures; written or compared in the last cell
pins = {m: d2l.HF_REVISIONS.get(m) or d2l.HF_ENCODER_REVISIONS.get(m)
        for m in (EMBEDDER, PPL_MODEL)}
pins[LABELLER] = d2l.EDU_LABELLER_LOCAL['revision']
pins[RELEASED] = d2l.LM_DATA_SOURCES['fineweb-edu-classifier'][2]
print(f'GPU={GPU}, SMALL={SMALL}, regenerating: '
      f'{", ".join(sorted(RERUN)) or "none"}')
for m, rev in pins.items():
    print(f'  {m}@{rev[:8]}')
```

The registry adds seven files. The 22,000 labelled documents and the audit
stream are FineWeb text, which its ODC-By licence lets us host with
attribution, and every cell that prints their text prints the attribution
too. Nothing derived from our own crawl text is hosted. The flags of the crawl
documents hold ids, reason codes and scores; their vectors, computed from text
we may not redistribute, are cached on the machine that computed them; and the
review file holds document ids and the judge's one-sentence rationales.

<!-- Registrations: the audit stream (2026-11-20) and the six artifacts of the 2026-11-21 regeneration (four RTX 4090s, vLLM 0.33.0, RedHatAI/Qwen3.8-27B-INT4 at 71dface3); a new regeneration writes new versions (-v2) and never overwrites these. -->

<a id="quality-filtering-data-hub" name="quality-filtering-data-hub"></a>

```python
%%tab pytorch
#@save
d2l.DATA_HUB['lm-data-audit-stream-v1'] = (  # FineWeb text, ODC-By: the
    # audit stream, six FineWeb-2 slices, same-host documents (20.3);
    # tools/build_lm_data_sources.py audit-stream
    d2l.LM_DATA_URL + 'lm-data-audit-stream-v1.parquet',
    '231fc997824464048a579b133d235f6103dbf957')
d2l.DATA_HUB['lm-edu-annot-22k-v1'] = (  # FineWeb text, ODC-By: 22,000
    # documents with Llama-3-70B's and Qwen3.8-27B's scores (20.2)
    d2l.LM_DATA_URL + 'lm-edu-annot-22k-v1.parquet',
    '4a1c7d61d13569c381eacf0421c9be071c06b201')
d2l.DATA_HUB['lm-data-emb-qwen3emb-v1'] = (  # embeddings and released
    # classifier scores of the annotations and the stream (20.2)
    d2l.LM_DATA_URL + 'lm-data-emb-qwen3emb-v1.npz',
    'dbd67d20099a04c590c1cfaaa7f19a9ea2256550')
d2l.DATA_HUB['lm-data-quality-results-v1'] = (  # 20.2's numbers
    d2l.LM_DATA_URL + 'lm-data-quality-results-v1.json',
    'e7bb769dcf59c793d5a45b586fa4fcd7c798bef2')
d2l.DATA_HUB['lm-quality-head-v1'] = (  # the regression head (20.2)
    d2l.LM_DATA_URL + 'lm-quality-head-v1.npz',
    '4f646fc8adb2503267b2904ecdff2521604e06fd')
d2l.DATA_HUB['lm-c1-docs-v1'] = (  # c0 ids with rule codes and edu_score,
    # no text (20.2)
    d2l.LM_DATA_URL + 'lm-c1-docs-v1.jsonl.gz',
    'd820ecb7bebfbcc9ca5e88e4e7f9edca8a4432de')
d2l.DATA_HUB['lm-data-removal-labels-v1'] = (  # Qwen3.8-27B's keep or drop
    # on 200 removed stream documents, ids and rationales (20.2)
    d2l.LM_DATA_URL + 'lm-data-removal-labels-v1.jsonl',
    '5d9dcdb686c6747538cbd512f2e1dfb881805f1c')

QUALITY_KEYS = ('lm-edu-annot-22k-v1', 'lm-data-audit-stream-v1',
                'lm-data-emb-qwen3emb-v1', 'lm-quality-head-v1',
                'lm-c1-docs-v1', 'lm-data-quality-results-v1',
                'lm-data-removal-labels-v1')
say('registered:', ', '.join(k for k in QUALITY_KEYS if k in d2l.DATA_HUB)
    or 'none', '| pending:', ', '.join(
        k for k in QUALITY_KEYS if k not in d2l.DATA_HUB) or 'none')
```

The first cell computes how much of this dump FineWeb-Edu keeps, from the row
counts of the two datasets, and prints the two pages. Both come from the audit
stream, a sample of FineWeb's output introduced below, and both are chosen by
rule, not by us. The first is the page with the lowest score from our
classifier among the pages that pass every rule and have at least 1,500
characters. The second is the page with the lowest score among those our
classifier removes and the review at the end of the section would keep.

<a id="quality-filtering-opening" name="quality-filtering-opening"></a>

```python
%%tab pytorch
ATTRIBUTION = ('Text: FineWeb, HuggingFaceFW/fineweb, CC-MAIN-2025-05 '
               '(ODC-By 1.0)')
kept, total = 19_287_119, 265_662_695  # the two dataset cards' row counts
print(f'FineWeb-Edu keeps {kept:,} of FineWeb\'s {total:,} documents of '
      f'CC-MAIN-2025-05: {kept / total:.2%}')
STREAM = pd.read_parquet(d2l.lm_artifact('lm-data-audit-stream-v1'))
S = STREAM[STREAM.role == 'stream'].reset_index(drop=True)
REG = d2l.lm_registered('lm-data-quality-results-v1')
REG = None if REG is None else json.load(open(REG))
if REG is None:
    print('the two excerpts are chosen by rules later in this notebook; '
          'they appear once its results are registered')
else:
    by_id = S.set_index('id').text
    phone = re.compile(r'\+?\d[\d ()./-]{7,}\d')  # spam prints numbers
    for title, key in (
            ('passes every rule, at least 1,500 characters, lowest score '
             'of our classifier', 'low_score_id'),
            ('removed by our classifier, labelled "keep" in the review, '
             'lowest score', 'kept_label_id')):
        doc = REG['opening'].get(key)
        if doc is None:
            continue
        say(f'\n{title} ({doc}):')
        text = phone.sub(lambda m: '<PHONE>' if sum(map(str.isdigit, m[0]))
                         >= 9 else m[0], d2l.scrub_pii(by_id[doc][:600])[0])
        print(textwrap.fill(text.replace('\n', ' ') + ' …',
                            100, initial_indent='  ',
                            subsequent_indent='  '))
    print('\n' + ATTRIBUTION)
```

FineWeb-Edu keeps about one FineWeb document in fourteen. The first page shows
why rules alone cannot make that cut. It is long, its sentences end in full
stops, it uses enough common English words and repeats no line, so it passes
every rule; only a reader, human or model, notices that it sells spells and
prints a phone number twice (masked here). The second page shows the opposite
failure. It opens with a sales pitch for an interview platform and then turns
into a guide to hiring software engineers, coherent and useful to the right
reader. A rubric that asks for material to teach schoolchildren gives it
almost nothing, and the classifier that learned the rubric removes it. Keep
both pages in mind. Everything below is a way of deciding between pages like
these, at the scale of billions.

### Filters Without Labels <a id="subsec_lm_quality_rules" name="subsec_lm_quality_rules"></a>

The oldest filters need no labelled data at all. Either people write down what
a bad page looks like, or a language model of clean text says how surprising a
page is.

#### Heuristic Rules <a id="heuristic-rules" name="heuristic-rules"></a>

Rules came first because they cost almost nothing and say why they fired.
DeepMind's Gopher models were trained on text filtered by two families of
them (Rae, 2021). The *quality* rules bound simple statistics of a
document: between 50 and 100,000 words, a mean word length between 3 and 10
characters, few `#` symbols and ellipses, at most 90% of lines starting with a
bullet and at most 30% ending with an ellipsis, at least 80% of words
containing a letter, and at least two of eight common English words such as
*the*, *of* and *with*. The *repetition* rules catch pages that say the same
thing many times: duplicated lines and paragraphs, and too many characters
inside the most frequent 2-, 3- and 4-grams or inside 5- to 10-grams that occur
more than once. C4 (Raffel, 2020) added a rule about sentences:
once short lines, JavaScript warnings and cookie notices are set aside, a
document needs at least five sentences, and none of its lines may contain
"lorem ipsum" or a curly brace.

FineWeb (Penedo et al., 2024) kept both families and added
rules of its own, chosen by training small models on the output of each
candidate filter: too few lines ending in terminal punctuation, too many lines
under 30 characters, too many characters in duplicated lines, and too many
line breaks per word. Its paper reports that the first three together remove
about 22% of the tokens and that it dropped C4's rule that removes every line
without terminal punctuation, which alone removed about 30%. Our thresholds
are those of datatrove, the code that produced the corpus, and
[Table: The heuristic rules, in the order `heuristic_filters` applies them](#tab_lm_quality_rules) lists the fifteen rules with their reason
codes.

The heuristic rules, in the order `heuristic_filters` applies them. The thresholds are those of datatrove 0.10.1, the code FineWeb ran.

<a id="tab_lm_quality_rules" name="tab_lm_quality_rules"></a>

| family | source | reason codes | what it catches |
|:--|:--|:--|:--|
| Gopher repetition | Rae et al. (2021), Table A1 | `gopher_dup_text`, `gopher_top_ngram`, `gopher_dup_ngram` | repeated lines and paragraphs; text dominated by one phrase or by repeated 5- to 10-grams |
| Gopher quality | Rae et al. (2021) | `gopher_words`, `gopher_word_len`, `gopher_symbols`, `gopher_bullets`, `gopher_ellipsis`, `gopher_alpha`, `gopher_stop_words` | fragments and walls of text, keyword lists, tables of numbers, hashtag clouds, text without English function words |
| C4 | Raffel et al. (2020), as FineWeb ran it | `c4_quality` | fewer than five sentences, placeholder text, code |
| FineWeb | Penedo et al. (2024) | `fw_line_punct`, `fw_short_lines`, `fw_dup_chars`, `fw_list_ratio` | menus, lists of links, navigation, repeated lines |

Each rule has a stable reason code, and `heuristic_filters` returns, in this
order, the codes of every rule that fires; an empty list keeps the document.
A stage that removes documents charges each one to the first rule that fires,
the charging rule of [Section 20.1](#sec_lm_crawl), so the manifest can say how many
documents each rule removed while the cells can still count every rule that
fired.

<a id="quality-filtering-rules-def" name="quality-filtering-rules-def"></a>

```python
%%tab pytorch
#@save
GOPHER_CFG = {  # reason code: thresholds, in the order FineWeb applies them
    # Gopher repetition (Rae et al., 2021, Table A1)
    'gopher_dup_text': dict(para=0.3, para_chars=0.2, line=0.3,
                            line_chars=0.2),
    'gopher_top_ngram': dict(top={2: 0.2, 3: 0.18, 4: 0.16}),
    'gopher_dup_ngram': dict(dup={5: 0.15, 6: 0.14, 7: 0.13, 8: 0.12,
                                  9: 0.11, 10: 0.10}),
    # Gopher quality
    'gopher_words': dict(min=50, max=100_000),  # words with a letter or digit
    'gopher_word_len': dict(min=3, max=10),     # their mean length
    'gopher_symbols': dict(max=0.1),     # '#' or ellipses per token
    'gopher_bullets': dict(max=0.9),     # lines starting with a bullet
    'gopher_ellipsis': dict(max=0.3),    # lines ending with an ellipsis
    'gopher_alpha': dict(min=0.8),       # tokens with a letter
    'gopher_stop_words': dict(min=2, words=('the', 'be', 'to', 'of', 'and',
                                            'that', 'have', 'with')),
    # C4 (Raffel et al., 2020) as FineWeb ran it: no line-punctuation rule
    'c4_quality': dict(min_sentences=5, min_line_words=3, max_word_len=1000),
    # FineWeb's own rules (Penedo et al., 2024; datatrove 0.10.1 values)
    'fw_line_punct': dict(min=0.12),     # lines ending in . ! ? (and CJK)
    'fw_short_lines': dict(max=0.67, chars=30),
    'fw_dup_chars': dict(max=0.01),      # characters in repeated lines
    'fw_list_ratio': dict(max=0.3)}      # newlines per token

#@save
def heuristic_filters(text, cfg=None):
    """The reason codes of the rules in cfg (default GOPHER_CFG) that fire
    on text, in cfg's order; an empty list keeps the document. Thresholds
    and their direction follow datatrove's filters; words are word and
    punctuation tokens (d2l._rule_words), so an unspaced script has few,
    very long words."""
    cfg = d2l.GOPHER_CFG if cfg is None else cfg
    words = d2l._rule_words(text)
    alnum = [w for w in words if not d2l._rule_is_symbol(w)]
    n_tok, n_chr = max(len(words), 1), max(len(text), 1)
    all_lines = text.splitlines() or ['']
    lines = [l for l in text.split('\n') if l.strip()] or ['']
    paras = re.split(r'\n{2,}', text.strip())
    breaks = re.split(r'\n+', text)
    stops = lambda c: len(set(words) & set(c['words']))
    checks = {
        'gopher_dup_text': lambda c: (
            d2l._rule_dups(paras)[0] / len(paras) > c['para'] or
            d2l._rule_dups(paras)[1] / n_chr > c['para_chars'] or
            d2l._rule_dups(breaks)[0] / len(breaks) > c['line'] or
            d2l._rule_dups(breaks)[1] / n_chr > c['line_chars']),
        'gopher_top_ngram': lambda c: any(
            d2l._rule_top_ngram(words, n) / n_chr > f
            for n, f in c['top'].items()),
        'gopher_dup_ngram': lambda c: any(
            d2l._rule_dup_ngram(words, n) / n_chr > f
            for n, f in c['dup'].items()),
        'gopher_words': lambda c: not c['min'] <= len(alnum) <= c['max'],
        'gopher_word_len': lambda c: bool(alnum) and not (
            c['min'] <= np.mean([len(w) for w in alnum]) <= c['max']),
        'gopher_symbols': lambda c: max(
            text.count('#'), text.count('...') + text.count('…')
        ) / n_tok > c['max'],
        'gopher_bullets': lambda c: np.mean([
            l.lstrip().startswith(('•', '-')) for l in all_lines]) > c['max'],
        'gopher_ellipsis': lambda c: np.mean([
            l.rstrip().endswith(('...', '…')) for l in all_lines]) > c['max'],
        'gopher_alpha': lambda c: np.mean([
            any(ch.isalpha() for ch in w) for w in words or ['']]) < c['min'],
        'gopher_stop_words': lambda c: stops(c) < c['min'],
        'c4_quality': lambda c: d2l._rule_c4(text, c),
        'fw_line_punct': lambda c: np.mean([
            l.endswith(d2l._TERMINAL_PUNCT) for l in lines]) < c['min'],
        'fw_short_lines': lambda c: np.mean([
            len(l) <= c['chars'] for l in lines]) > c['max'],
        'fw_dup_chars': lambda c: d2l._rule_dups(lines)[1] / max(
            len(text.replace('\n', '')), 1) > c['max'],
        'fw_list_ratio': lambda c: text.count('\n') / n_tok > c['max']}
    return [code for code, c in cfg.items() if checks[code](c)]
```

Each rule comes with a fixture, a short hand-written document that fires that
rule and no other. A plain paragraph about a river valley fires nothing, and
each fixture changes it just enough to break one rule: a sentence repeated
four times, every sentence turned into a bullet, a run of year numbers
inserted. A threshold that drifts, or a new rule that overlaps an old one,
fails this table at once.

<a id="quality-filtering-rules-fixtures" name="quality-filtering-rules-fixtures"></a>

```python
%%tab pytorch
#@save
_FIXTURE_BASE = (  # a plain paragraph that every rule keeps
    'The river rises in the hills to the north and flows south through '
    'the valley for about forty kilometres.\nFarmers along its banks have '
    'used the water to irrigate their fields of wheat and barley for '
    'centuries.\nIn spring the snow melts and the river floods the low '
    'meadows, which is why the old villages stand on higher ground.\nToday '
    'a small dam near the town holds back some of that water, and the lake '
    'behind it is popular with anglers and families with children.\nThe '
    'local museum has a fine exhibition that explains how the valley '
    'changed over the last two hundred years.')

#@save
QUALITY_FIXTURES = {  # reason code: a document that fires exactly that code
    'keep': _FIXTURE_BASE,
    'gopher_dup_text': '\n\n*\n\n'.join(_FIXTURE_BASE.split('\n')),
    'gopher_top_ngram': _FIXTURE_BASE.replace(
        'about forty kilometres.', 'about forty kilometres. ' +
        'cheap flights cheap flights cheap flights cheap flights '
        'cheap flights to the coast.'),
    'gopher_dup_ngram': _FIXTURE_BASE.replace(
        'centuries.', 'centuries. ' + ' '.join(
            ['Each autumn they store the grain in wooden barns near the '
             'mill.'] * 4)),
    'gopher_words': (
        'Rain fell on the hills overnight.\nThe river rose by morning.\n'
        'Farmers moved their sheep uphill.\nSchools stayed open as usual.\nBy '
        'noon the water began to drop.'),
    'gopher_word_len': (
        'Telecommunications infrastructure modernization necessitates '
        'comprehensive interdisciplinary collaboration.\nInternationalization '
        'requirements complicate straightforward implementation strategies '
        'considerably.\nSophisticated electromechanical instrumentation '
        'guarantees extraordinarily reproducible measurements.\nUnprecedented '
        'computational capabilities revolutionized pharmaceutical development '
        'methodologies.\nEnvironmental sustainability considerations '
        'increasingly influence architectural decisionmaking.\nParliamentary '
        'representatives overwhelmingly supported comprehensive '
        'transportation legislation.\nMicroelectronics manufacturers '
        'anticipate extraordinary semiconductor shortages throughout '
        'Southeast Asia.\nThe '
        'characteristically understated documentation and the '
        'multidisciplinary acknowledgements impressed reviewers.'),
    'gopher_symbols': _FIXTURE_BASE.replace(
        'centuries.', 'centuries. ' + ' '.join(
            '#' + t for t in ('farm wheat barley water valley river spring '
                              'snow flood dam lake museum anglers families '
                              'meadows villages hills history fishing').split()
        ) + '.'),
    'gopher_bullets': '\n'.join(
        '- ' + s.strip() + '.' for s in _FIXTURE_BASE.split('.') if s.strip()),
    'gopher_ellipsis': _FIXTURE_BASE.replace('.\n', ' and more...\n'),
    'gopher_alpha': _FIXTURE_BASE.replace(
        'centuries.', 'centuries. Yearly yields were ' +
        ' '.join(str(v) for v in range(1903, 1990, 2)) + '.'),
    'gopher_stop_words': (
        'Fresh bread comes out from our ovens every morning at six.\nOur '
        'bakers use stone mills for whole grain rye flour.\nCustomers love '
        'almond croissants filled from pastry cream made in house.\nWe bake '
        'wedding cakes for small or large parties on request.\nGluten free '
        'loaves are available on Fridays at both shops.\nGift vouchers make '
        'great presents for friends who enjoy good food.\nPlease ask staff '
        'about seasonal specials before you order online.'),
    'c4_quality': _FIXTURE_BASE.replace(
        'centuries.', 'centuries. Lorem ipsum dolor sit amet, consectetur.'),
    'fw_line_punct': _FIXTURE_BASE.replace('.\n', '\n').replace(
        'years.', 'years'),
    'fw_short_lines': (
        'The river rises in the hills\nto the north and flows south\nthrough '
        'the valley for about\nforty kilometres.\nFarmers along its banks '
        'have\nused the water to irrigate\ntheir fields of wheat and\nbarley '
        'for centuries.\nIn spring the snow melts and\nthe river floods the '
        'low\nmeadows, which is why the\nold villages stand on higher\n'
        'ground.\nToday a small dam near the\ntown holds back some of that\n'
        'water, and the lake behind\nit is popular with anglers\nand '
        'families with children.\nThe local museum has a fine\nexhibition '
        'that explains how\nthe valley changed over the\nlast two hundred '
        'years.'),
    'fw_dup_chars': _FIXTURE_BASE + '\nRead more about the valley.\n'
                    'Read more about the valley.',
    'fw_list_ratio': (
        'Blacksmiths tapestries fishermen\nOld town\nCathedrals architects '
        'musicians\nWaterfalls farmhouses sculptors\nNew bridge\nCarpenters '
        'woodcarvers gardeners\nStorytellers travellers lanterns.\nQuiet '
        'lanes\nMonasteries shepherdess chestnuts\nInnkeepers fishermen '
        'surveyors\nRiver mills\nTapestries musicians engineers\nArchitects '
        'sculptors vineyards\nStone walls\nFarmhouses gardeners orchards.\n'
        'Woodcarvers lanterns pilgrims\nOver the hills and\nTravellers '
        'chestnuts blacksmiths\nShepherdess surveyors cathedrals\nGreen '
        'fields\nFishermen engineers waterfalls\nMusicians vineyards '
        'carpenters.\nBright mornings\nSculptors orchards storytellers\n'
        'Gardeners pilgrims monasteries\nCold winters\nLanterns blacksmiths '
        'innkeepers\nChestnuts cathedrals tapestries\nLong summers\nSurveyors '
        'waterfalls architects.')}

rows = []
for code, text in d2l.QUALITY_FIXTURES.items():
    fired = d2l.heuristic_filters(text)
    rows.append(dict(fixture=code, fired=', '.join(fired) or '(keep)',
                     ok=fired == ([] if code == 'keep' else [code])))
print(pd.DataFrame(rows).to_string(index=False))
assert all(r['ok'] for r in rows), 'a fixture fires another rule'
assert set(d2l.QUALITY_FIXTURES) - {'keep'} == set(d2l.GOPHER_CFG)
```

Our rules are a reimplementation, and the code FineWeb actually ran is
datatrove's. A table computed once with datatrove 0.10.1, in an environment of
its own, compares the two on 2,000 of our crawl documents, for each family of
filters and for the whole sequence as FineWeb ran it.

<a id="quality-filtering-rules-parity" name="quality-filtering-rules-parity"></a>

```python
%%tab pytorch
PARITY_FILE = os.path.join('..', 'data', 'lm', 'datatrove-parity-v1.json')
if 'quality-results' in RERUN:  # computed once by the sources builder
    assert os.path.exists(PARITY_FILE), (
        f'{PARITY_FILE} is missing: run tools/build_lm_data_sources.py '
        'before regenerating quality-results')
    PARITY = json.load(open(PARITY_FILE))
else:
    PARITY = REG.get('parity') if REG else None
R['parity'] = PARITY
if PARITY is None:  # results registered before the table existed
    print('datatrove parity table pending (tools/build_lm_data_sources.py '
          f'writes {PARITY_FILE})')
else:
    say(f'{PARITY["n_docs"]:,} c0 documents, datatrove '
        f'{PARITY["datatrove_version"]}; per filter, the share of '
        'documents on which both implementations decide alike:')
    print(pd.DataFrame(PARITY['filters']).to_string(index=False))
    for reason, count in PARITY['disagreements'].items():
        print(f'  {count:4d}  {reason}')
```

The two implementations decide alike on more than 99% of the documents for
the repetition, C4 and FineWeb families, and on about 96% for the Gopher
quality rules and for the whole sequence. The disagreements have ordinary
causes. The largest, 58 documents that datatrove removes for too few
alphabetic words and we keep, comes from the word tokenizer: datatrove and our
regular expression split text into words differently, so a document near the
80% threshold can fall on either side. C4's 11 come from sentence splitting,
which datatrove does with NLTK's sentence splitter and we do at a full stop
followed by a space. In the sequence, 27 documents fail our line-punctuation
rule and pass datatrove's, because datatrove's C4 filter deletes lines before
FineWeb's rules see the text, and because datatrove accepts many more
characters as terminal punctuation. We keep our implementation, which is short
enough to read, and the table records where it departs from FineWeb's.

Now the rules on two corpora. The first is c0, the crawl documents of
[Section 20.1](#sec_lm_crawl), which no quality filter has touched. The second is the
*audit stream*: 20,000 documents of FineWeb's output for the same dump, every
45th row of one of its files, without the rows of our archive file. FineWeb has
already applied these rules to the stream, so a rule that still fires there
marks a place where our implementation and FineWeb's disagree. The cell also
applies the rules to 500 documents in each of six languages from FineWeb-2,
FineWeb's multilingual successor, which filtered each language with rules
adapted to it.

<a id="quality-filtering-rules-run" name="quality-filtering-rules-run"></a>

```python
%%tab pytorch
def run_rules(texts):
    with concurrent.futures.ProcessPoolExecutor(
            min(8, os.cpu_count()),
            mp_context=multiprocessing.get_context('spawn')) as ex:
        return list(ex.map(d2l.heuristic_filters, texts, chunksize=100))

t0 = time.time()
C0 = d2l.c0_documents()  # rebuilt from the pinned range (cached)
C0_CODES = dict(zip([d.id for d in C0], run_rules([d.text for d in C0])))
STREAM['codes'] = run_rules(STREAM.text.tolist())
S['codes'] = STREAM.codes[STREAM.role == 'stream'].to_list()
print(f'rules on {len(C0):,} c0 and {len(STREAM):,} stream documents: '
      f'{time.time() - t0:.0f} s')

def histogram(codes):
    first = collections.Counter(c[0] for c in codes if c)
    fired = collections.Counter(x for c in codes for x in c)
    return first, fired

rows = []
for name, codes in (('c0', list(C0_CODES.values())), ('stream', S.codes)):
    first, fired = histogram(codes)
    for code in d2l.GOPHER_CFG:
        rows.append(dict(corpus=name, code=code, first=first[code],
                         fired=fired[code]))
hist = pd.DataFrame(rows).pivot(index='code', columns='corpus',
                                values=['first', 'fired'])
hist = hist.reindex(list(d2l.GOPHER_CFG)).fillna(0).astype(int)
print(hist.to_string())
for name, codes in (('c0', list(C0_CODES.values())), ('stream', S.codes)):
    n_drop = sum(bool(c) for c in codes)
    print(f'{name}: {len(codes):,} in, {n_drop:,} removed '
          f'({n_drop / len(codes):.1%}), {len(codes) - n_drop:,} kept')
pairs = collections.Counter(
    (a, b) for c in C0_CODES.values() for i, a in enumerate(c)
    for b in c[i + 1:])
say('c0, rules that fire together most often:',
    '; '.join(f'{a} + {b} ({n:,})' for (a, b), n in pairs.most_common(3)))

FW2_LANGS = ('deu_Latn', 'swh_Latn', 'hin_Deva', 'cmn_Hani', 'jpn_Jpan',
             'tha_Thai')
rows = []
for lang in FW2_LANGS:
    codes = STREAM.codes[STREAM.role == f'fw2_{lang}']
    k, n = sum(bool(c) for c in codes), len(codes)
    lo, hi = d2l.wilson_ci(k, n)
    first = collections.Counter(c[0] for c in codes if c).most_common(1)
    other = sum(bool(set(c) - {'gopher_stop_words'}) for c in codes)
    rows.append(dict(language=lang, n=n, removed=k, rate=k / n, lo=lo,
                     hi=hi, top_rule=first[0][0] if first else '-',
                     rate_without_stop_words=other / n))
LANG_TABLE = pd.DataFrame(rows)
print('FineWeb-2 (each already filtered with its own language rules), '
      'under these English rules:')
print(LANG_TABLE.round(3).to_string(index=False))
R['rules'] = dict(hist=hist.reset_index().to_dict('list'),
                  c0_removed=sum(bool(c) for c in C0_CODES.values()),
                  stream_removed=int(S.codes.map(bool).sum()),
                  pairs=[[a, b, n] for (a, b), n in pairs.most_common(3)],
                  languages=LANG_TABLE.to_dict('records'))
```

On c0 the rules remove 2,256 of 3,288 documents, about 69%; on the stream they
remove 317 of 20,000, or 1.6%. The column `first` says which rule each removal
is charged to: duplicated text leads with 571 documents, followed by too few
alphabetic words (403) and too few words (322). The column `fired` tells a
different story. The line-punctuation rule fires on 1,150 documents and the
duplicated-character rule on 937, but both come late in the order, so their
documents are usually charged to an earlier rule. The pairs that fire together
most often, alphabetic words with line punctuation and line punctuation with
short lines, describe one kind of page: a column of short lines without full
stops, such as a menu, a list of links or a table of products. The drop
counts of a manifest therefore depend on the order of the rules, while the set
of documents kept does not.

On the stream, FineWeb's four rules never fire, which is what a faithful
reimplementation should give. What does fire are the word-based Gopher rules
(alphabetic words 108 times, word count 104), the same rules on which the
parity table found differences: most of the stream's 1.6% are documents near a
word-count threshold that the two tokenizers count differently.

The six languages show what English rules do elsewhere. German and Swahili
lose 96% and 93% of their documents, almost all to the stop-word rule, which
asks for two of eight English function words; without that rule they would
lose 28% and 16%. Chinese, Japanese and Thai lose every document. These
scripts do not separate words with spaces, so a run of characters between two
punctuation marks counts as one "word", a page has few long words and many
punctuation tokens, and the word-count or alphabetic-word rule fires on every
page. Hindi does put spaces between words and loses every document too, but
the cause lies in our code, not in the rules. Our word pattern uses Python's
`\w`, which does not count the vowel signs of Devanagari as word characters,
so each word breaks into fragments of one or two letters and the mean word
length falls below 3. Datatrove's word tokenizer keeps the signs with their
letters, so the 100% for Hindi measures our reimplementation, not the rules as
FineWeb ran them. Every one of these documents had already passed FineWeb-2's
own filters for its language. A removal rate of 100% on Thai measures the
rules, not the Thai web.

#### Perplexity Filters <a id="subsec_lm_quality_ppl" name="subsec_lm_quality_ppl"></a>

A different cheap filter replaces the rules by a language model. CCNet
(Wenzek et al., 2020) trained a small n-gram model on Wikipedia in each
language, scored every crawled paragraph with it, and split the crawl into
thirds of low, medium and high perplexity; the low third resembles Wikipedia
most. The idea is appealing: a model of clean text should find clean text
predictable. We test it with a small released decoder, Qwen3-0.6B-Base, as
the model of clean text. The cell computes each document's mean negative
log-likelihood per token over its first 512 tokens, for 3,000 stream
documents, and prints the ten most and the ten least predictable.

<a id="quality-filtering-ppl" name="quality-filtering-ppl"></a>

```python
%%tab pytorch
N_PPL = 60 if SMALL else 3000  # stream documents scored
model, tok = d2l.load_hf(PPL_MODEL, dtype=DTYPE)
dev = next(model.parameters()).device
sample = S.sample(n=N_PPL, random_state=0).reset_index(drop=True)
ids = tok(sample.text.tolist(), truncation=True, max_length=MAX_LEN,
          add_special_tokens=False)['input_ids']
nll, t0 = np.empty(len(ids)), time.time()
for b in d2l._edu_batches([len(r) for r in ids], 8, 8 * MAX_LEN):
    T = len(ids[b[0]])  # right padding: the mask hides the tail
    X = torch.tensor([ids[i] + [0] * (T - len(ids[i])) for i in b],
                     device=dev)
    mask = torch.tensor([[1] * len(ids[i]) + [0] * (T - len(ids[i]))
                         for i in b], device=dev)
    with torch.inference_mode():
        z = model(input_ids=X, attention_mask=mask).logits[:, :-1].float()
        ce = F.cross_entropy(z.transpose(1, 2), X[:, 1:], reduction='none')
        nll[b] = ((ce * mask[:, 1:]).sum(1) / mask[:, 1:].sum(1)).cpu()
print(f'{len(ids):,} documents in {time.time() - t0:.0f} s, {d2l.lm_peak()}')
del model
d2l.lm_free()
sample['nll'] = nll
q = np.quantile(nll, [0.05, 0.25, 0.5, 0.75, 0.95])
print('NLL per token (nats), 5/25/50/75/95th percentiles:',
      ' '.join(f'{v:.2f}' for v in q))
order = sample.sort_values('nll')
for title, part in (('lowest', order.head(10)), ('highest', order.tail(10))):
    print(f'\n10 {title}:')
    for _, r in part.iterrows():
        print(f'  {r.nll:5.2f}  {r.text[:80]!r}')
print('\n' + ATTRIBUTION)
if not SMALL:
    R['ppl'] = dict(n=len(ids), quantiles=q.tolist(),
                    lowest=order.id.head(10).tolist(),
                    highest=order.id.tail(10).tolist())
```

The median document costs about 2.9 nats per token. The most predictable
documents are not the best ones. They are a forum's boilerplate ("Please be
mindful of our community standards") and a run of fluent, generic explainers:
"Operating systems are the software that manages ...", "In today's digital
age, a strong online presence is crucial ...", "Greetings, readers! I am
excited to delve into the topic of ...". Much of this reads as if a language
model had written it, and a language model finds such text predictable for the
obvious reason. The least predictable documents are mostly spun text ("As have
a peek at these guys you can see regarding the a lot more than pokies"),
together with a few honest informal pages, such as a comment on a garden blog
and a site of railway photographs. Perplexity measures resemblance to the
reference model's training data. Very low values flag boilerplate and
machine-written prose, very high values flag spun text and also unusual but
genuine writing, and neither end is a definition of quality.

### Classifiers on Model Labels <a id="subsec_lm_quality_classifier" name="subsec_lm_quality_classifier"></a>

The rules and the perplexity filter define quality by statistics that are easy
to compute and far from what we care about. The classifier recipe moves the
definition into words. Somebody writes a rubric, a large model applies it to a
sample of documents, a small model learns to predict the large model's score
from a document, and a threshold on the small model's prediction selects the
corpus. The large model reads perhaps half a million documents; the small one
reads billions. FineWeb-Edu is the best-known instance. Llama-3-70B-Instruct
scored 450,000 FineWeb documents under an additive rubric, a regression head
on a frozen encoder of 109M parameters learned the scores, and the corpus
keeps the documents whose rounded prediction is at least 3. DCLM (Li et al.,
2024) instead trained a fastText classifier to separate instruction-style text
and well-rated answers from a forum of explanations from random web pages, and
kept the top tenth of its pool by that classifier's score. Nemotron-CC (Su et
al., 2024) combines several classifiers and sorts documents into quality
buckets, which a mixture can weight separately instead of cutting at one
threshold.

The rubric is the definition. FineWeb-Edu's asks whether "the page has a high
educational value and could be useful in an educational setting for teaching
from primary school to grade school levels", and awards points one at a time:
a first for "some basic information relevant to educational topics", a third
if the extract "is appropriate for educational use and introduces key concepts
relevant to school curricula", a fifth only if it "is outstanding in its
educational value". A page about hiring engineers earns at most the first
point, however well it is written. `EDU_RUBRIC` holds the released prompt word
for word; the extract it scores is a document's first 1,500 characters.

<a id="quality-filtering-label-def" name="quality-filtering-label-def"></a>

```python
%%tab pytorch
#@save
EDU_RUBRIC = (  # the released annotation prompt (HuggingFaceFW/fineweb-edu-
    # llama3-annotations, ODC-By); the extract is the text's first 1,500
    # characters (the released prompts hold such a cut)
    'Below is an extract from a web page. Evaluate whether the page has a '
    'high educational value and could be useful in an educational setting '
    'for teaching from primary school to grade school levels using the '
    'additive 5-point scoring system described below. Points are '
    'accumulated based on the satisfaction of each criterion:\n\n'
    '- Add 1 point if the extract provides some basic information relevant '
    'to educational topics, even if it includes some irrelevant or '
    'non-academic content like advertisements and promotional material.\n'
    '- Add another point if the extract addresses certain elements '
    'pertinent to education but does not align closely with educational '
    'standards. It might mix educational content with non-educational '
    'material, offering a superficial overview of potentially useful '
    'topics, or presenting information in a disorganized manner and '
    'incoherent writing style.\n'
    '- Award a third point if the extract is appropriate for educational '
    'use and introduces key concepts relevant to school curricula. It is '
    'coherent though it may not be comprehensive or could include some '
    'extraneous information. It may resemble an introductory section of a '
    'textbook or a basic tutorial that is suitable for learning but has '
    'notable limitations like treating concepts that are too complex for '
    'grade school students. \n'
    '- Grant a fourth point if the extract highly relevant and beneficial '
    'for educational purposes for a level not higher than grade school, '
    'exhibiting a clear and consistent writing style. It could be similar '
    'to a chapter from a textbook or a tutorial, offering substantial '
    'educational content, including exercises and solutions, with minimal '
    'irrelevant information, and the concepts aren\'t too advanced for '
    'grade school students. The content is coherent, focused, and valuable '
    'for structured learning.\n'
    '- Bestow a fifth point if the extract is outstanding in its '
    'educational value, perfectly suited for teaching either at primary '
    'school or grade school. It follows detailed reasoning, the writing '
    'style is easy to follow and offers profound and thorough insights '
    'into the subject matter, devoid of any non-educational or complex '
    'content.\n\nThe extract:\n{extract}\n\nAfter examining the extract: \n'
    '- Briefly justify your total score, up to 100 words.\n'
    '- Conclude with the score using the format: “Educational score:  '
    '<total points>”\n\nRemember to assess from the AI Assistant '
    'perspective, utilizing web search knowledge as necessary. To evaluate '
    'the response in alignment with this additive scoring model, we’ll '
    'systematically attribute points based on the outlined criteria.')

#@save
def edu_label_scores(model, tokenizer, prompts, batch_size=16, *,
                     max_batch_tokens=24_576, prefix='Educational score: ',
                     extra_space=False):
    """(len(prompts), 6) float64: the probabilities of the next tokens
    '0' ... '5' after each prompt as a user turn of the chat template
    (non-thinking), the assistant's answer started with prefix. Prompts are
    sorted by length and left-padded into batches of at most batch_size
    rows and max_batch_tokens tokens with padding (a longer prompt runs
    alone); only the last position's logits are computed; rows come back
    in input order. The prompt is tokenized as if the digit followed the
    prefix, so a prefix ending in spaces splits as in the model's own text.
    With extra_space, the probability of digit d also counts the answers
    that write one more space first: p(d) + p(space) p(d | space). The six
    probabilities need not sum to one: the rest is what the model puts on
    other tokens."""
    ids, digits, space = d2l._edu_label_ids(tokenizer, prompts, prefix,
                                            extra_space)
    want = digits + ([space] if extra_space else [])
    pad = tokenizer.pad_token_id
    pad = tokenizer.eos_token_id if pad is None else pad
    device = next(model.parameters()).device

    def last_probs(ids):
        out = np.empty((len(ids), len(want)))
        for b in d2l._edu_batches([len(r) for r in ids], batch_size,
                                  max_batch_tokens):
            T = len(ids[b[0]])
            X = torch.tensor([[pad] * (T - len(ids[i])) + ids[i] for i in b],
                             device=device)
            mask = torch.tensor([[0] * (T - len(ids[i])) + [1] * len(ids[i])
                                 for i in b], device=device)
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            with torch.inference_mode():
                z = model(input_ids=X, attention_mask=mask, position_ids=pos,
                          use_cache=False, logits_to_keep=1).logits[:, -1]
                out[b] = z.float().log_softmax(-1)[:, want].exp().cpu().numpy()
        return out

    P = last_probs(ids)
    if not extra_space:
        return P
    Q = last_probs([x + [space] for x in ids])
    return P[:, :6] + P[:, 6:7] * Q[:, :6]

```

The released protocol asks the model to write a justification of up to 100
words and then "Educational score: N". Generating a hundred words per document
is the slow part, and parsing them is fragile, so we skip it.
`edu_label_scores` starts the model's answer with the text
`Educational score: ` and reads, from one forward pass, the probabilities of
the six digits as the next token. The label is the most probable digit, and
the *expected score* $\sum\_d d\\,p(d) / \sum\_d p(d)$ keeps the model's
uncertainty as a number between 0 and 5. One detail matters more than it
looks. The released format puts two spaces before the digit, so a model may
write a second space and then the digit. With `extra_space` the probability
of digit $d$ is $p(d) + p(\textrm{space})\\, p(d \mid \textrm{space})$; for
Qwen3.8-27B that second path holds about 15% of the probability, and ignoring
it would change about one label in a hundred.

The labeller is Qwen3.8-27B in RedHat's W4A16 build, with weights stored in 4
bits and activations computed in 16 ([Reconstruction-Based Quantization](24_chapter_lm-11-compression.md#sec_lm_gptq)), which fits on
one 24 GB RTX 4090 where the 54 GB of its bf16 weights would not. A vLLM
server holds one copy per GPU, and `edu_label_scores_served` sends it the same
token ids that `edu_label_scores` would feed a local model. Each server takes
one request at a time. That is slower than it needs to be, and it is
deliberate. A server that batches concurrent requests changes the order of its
floating-point additions with the batch, so the probabilities of a prompt
depend on which other prompts share its batch, and a near tie can flip its
label. One request at a time, every server returns the same bits for the same
prompt
([Deterministic and Batch-Invariant Inference](24_chapter_lm-12-inference.md#sec_lm_deterministic_inference) explains why). A build reads the
labels, checks the provenance stored with them, and prints the pilot's check:
32 prompts scored again on another server, in reverse order.

<a id="quality-filtering-label-live" name="quality-filtering-label-live"></a>

```python
%%tab pytorch
LABEL_KEY = 'lm-edu-annot-22k-v1'
PROVENANCE = dict(labeller=f'{LABELLER}@{pins[LABELLER]}',
                  server=f'vLLM {d2l.EDU_LABELLER_LOCAL["vllm"]}',
                  score_prefix=SCORE_PREFIX, extra_space=EXTRA_SPACE)
if LABEL_KEY not in d2l.DATA_HUB:
    print(f'{LABEL_KEY} is not registered yet')
else:  # the labeller runs on four GPUs: a build reads its labels
    reg = pd.read_parquet(d2l.lm_artifact(LABEL_KEY))
    for k, v in PROVENANCE.items():
        assert (reg[k] == v).all(), f'the labels were made with another {k}'
    say('labels by', ', '.join(f'{k} {v!r}' for k, v in PROVENANCE.items()))
    one = reg[reg.qwen_probs_one.notna()]  # the pilot's check, stored
    P1, P = (np.stack(one[c].to_numpy()) for c in ('qwen_probs_one',
                                                    'qwen_probs'))
    print(f'{len(one)} prompts scored twice (another server, another '
          f'order): largest |dp| {np.abs(P1 - P).max():.4f}, same label '
          f'{np.mean(P1.argmax(1) == P.argmax(1)):.3f}')
```

The check agrees to the last printed digit. The labels were made once, in
three parts that `D2L_RERUN` can regenerate: `edu-label-pilot` labels the
2,000 test rows, and `edu-label-0` and `edu-label-1` the 18,000 training and
2,000 validation rows. Four servers, one per RTX 4090, labelled all 22,000
rows in about an hour. The pilot does one more thing. It asks the model for a
justification-first answer on each test row, under the released protocol, and
counts what the model writes between the colon and the digit: 1,970 of the
2,000 answers use one space and 30 use two, which fixed `SCORE_PREFIX` with
one space and kept the correction for a second. The same answers are a second
annotation of the test rows by the same model, which the label-noise ceiling
below needs.

<a id="quality-filtering-label-regen" name="quality-filtering-label-regen"></a>

```python
%%tab pytorch
ANNOT_FILE = os.path.join(RERUN_DIR, 'lm-edu-annot-22k-v1.parquet')
LABEL_PARTS = {  # name: (splits, positions in the sample's order)
    'edu-label-pilot': ('test', range(20000, 22000)),
    'edu-label-0': ('train', range(0, 9000)),
    'edu-label-1': ('train+val', range(9000, 20000))}
# the released format "Educational score:  N", and the markdown forms that
# instruction models write ("**Educational score:** 3", "...: **3**")
SCORE_RE = re.compile(r'Educational score:([\s*]*)(\d)', re.IGNORECASE)
MERGED = False  # whether this run wrote ANNOT_FILE

def with_servers(work):
    """work(urls) with one labeller server per visible GPU, stopped after."""
    servers = d2l.edu_label_servers()
    try:
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(len(servers)) as ex:
            urls = list(ex.map(lambda s: s.start(), servers))
        print(f'{len(urls)} labeller servers ready in '
              f'{time.time() - t0:.0f} s')
        return work(urls)
    finally:
        for s in servers:
            s.stop()

def label_part(name, base, urls, tok):
    splits, positions = LABEL_PARTS[name]
    rows = base.iloc[list(positions)]
    assert rows.split.isin(splits.split('+')).all(), f'{name}: other rows'
    t0 = time.time()
    P = d2l.edu_label_scores_served(urls, tok, rows.prompt.tolist(),
                                    model=LABELLER, prefix=SCORE_PREFIX,
                                    extra_space=EXTRA_SPACE,
                                    concurrency=LABEL_CONCURRENCY)
    print(f'{name}: {len(rows):,} rows in {time.time() - t0:.0f} s on '
          f'{len(urls)} servers')
    part = pd.DataFrame(dict(row=rows.row.to_numpy(), qwen_probs=list(P)))
    part = part.assign(**PROVENANCE)  # checked when the parts are merged
    if name == 'edu-label-pilot':
        # a server batches concurrent requests, which changes the order of
        # the additions and so the bits, so each server takes one at a
        # time; then 32 prompts across the length range give the same bits
        # on the last server, in reverse order
        order = np.argsort(rows.prompt.str.len().to_numpy(), kind='stable')
        pick = order[np.linspace(0, len(rows) - 1, 32).astype(int)]
        one = d2l.edu_label_scores_served(
            urls[-1:], tok, rows.prompt.iloc[pick[::-1]].tolist(),
            model=LABELLER, prefix=SCORE_PREFIX, extra_space=EXTRA_SPACE,
            concurrency=1)[::-1]
        dp = np.abs(one - P[pick]).max()
        same = np.mean(one.argmax(1) == P[pick].argmax(1))
        print(f'32 prompts again, on one server in reverse order: largest '
              f'|dp| {dp:.4f}, same label {same:.3f}')
        assert dp <= 1e-6, 'the scores depend on the server or the order'
        alone = [None] * len(part)
        for j, i in enumerate(pick):
            alone[i] = one[j]
        part['qwen_probs_one'] = alone
        # the released protocol on every pilot row (justify, then score):
        # the second annotation of the test rows
        just = rows
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(16 * len(urls)) as ex:
            gens = list(ex.map(lambda i: d2l._vllm_post(
                urls[i % len(urls)], '/chat/completions', dict(
                    model=LABELLER, temperature=0, seed=0, max_tokens=512,
                    messages=[{'role': 'user',
                               'content': just.prompt.iloc[i]}],
                    chat_template_kwargs={'enable_thinking': False})),
                range(len(just))))
        gens = [g['choices'][0]['message'] for g in gens]
        gens = [g.get('content') or g.get('reasoning_content') or ''
                for g in gens]
        found = [SCORE_RE.search(g) for g in gens]
        seps = collections.Counter(m.group(1) for m in found if m)
        print(f'{len(gens):,} justification-first answers in '
              f'{time.time() - t0:.0f} '
              f's; unparsable {sum(m is None for m in found)}; text between '
              'the colon and the digit: ' + ', '.join(
                  f'{k!r} {n}' for k, n in seps.most_common()))
        part['qwen_just_score'] = pd.array(
            [int(m.group(2)) if m else None for m in found], dtype='Int64')
        part['qwen_just_sep'] = [m.group(1) if m else None for m in found]
        part['qwen_just_text'] = gens
    # a temporary name, then a rename: a part written by another process
    # (the parts may run at once) is either absent or complete
    path = d2l.lm_save_table(f'{name}.{os.getpid()}.tmp.parquet', part,
                             on='row', key=LABEL_KEY)
    os.replace(path, os.path.join(RERUN_DIR, ARTIFACTS[name][1]))

if RERUN & set(LABEL_PARTS):
    base = d2l._edu_annot_sample()  # the 22,000 sampled rows, unlabelled
    tok = transformers.AutoTokenizer.from_pretrained(
        LABELLER, revision=pins[LABELLER])
    with_servers(lambda urls: [label_part(name, base, urls, tok) for name
                               in sorted(RERUN & set(LABEL_PARTS))])
    parts = [os.path.join(RERUN_DIR, ARTIFACTS[n][1]) for n in LABEL_PARTS]
    if all(map(os.path.exists, parts)):  # merge; the same bytes from any run
        lab = pd.concat([pd.read_parquet(p) for p in parts],
                        ignore_index=True)
        for k, v in PROVENANCE.items():  # all parts under this protocol
            assert (lab[k] == v).all(), f'a part has another {k}: rerun it'
        assert lab.row.is_unique and len(lab) == len(base)
        lab['qwen_probs_one'] = [x if isinstance(x, np.ndarray) else None
                                 for x in lab.qwen_probs_one]
        full = base.merge(lab, on='row', validate='1:1')
        P = np.stack(full.qwen_probs.to_numpy())
        full['qwen_score'] = P.argmax(1)
        full['qwen_expected'] = (P * np.arange(6)).sum(1) / P.sum(1)
        tmp = ANNOT_FILE + f'.{os.getpid()}.tmp'
        full.sort_values('row').to_parquet(tmp, index=False,
                                           compression='zstd')
        os.replace(tmp, ANNOT_FILE)
        MERGED = True
        print(f'merged {len(full):,} rows into {ANNOT_FILE}, sha1 '
              f'{hashlib.sha1(open(ANNOT_FILE, "rb").read()).hexdigest()}')
```

Our labels come from a newer model than FineWeb-Edu's. The 22,000 documents
are a sample of the released annotations, so each one also carries the score
that Llama-3-70B-Instruct gave it in 2024 under the same prompt. Comparing the
two is easy and easy to misread. Agreement with one labeller cannot show which
labels are better: where two labellers disagree, either may be wrong, and a
third model would only add a third opinion. Here the comparison is
descriptive. It tells us how the two models use the scale, and whether they
order documents alike; exercise [Two labellers, two filters](#ex_lm_quality-two-labellers) compares
the filters that the two labellers produce.

<a id="quality-filtering-agreement" name="quality-filtering-agreement"></a>

```python
%%tab pytorch
def load_annotations():
    """The labelled rows, sorted by row: this run's merge, else the
    registered file, else (a pilot run) the sample with the pilot's labels
    only."""
    if MERGED:
        print('labels: this run\'s merge')
        return pd.read_parquet(ANNOT_FILE)
    if LABEL_KEY in d2l.DATA_HUB:
        print(f'labels: {LABEL_KEY}')
        return pd.read_parquet(d2l.lm_artifact(LABEL_KEY))
    print('labels: the pilot\'s rows only')
    lab = pd.read_parquet(os.path.join(RERUN_DIR,
                                       ARTIFACTS['edu-label-pilot'][1]))
    df = d2l._edu_annot_sample().sort_values('row', ignore_index=True)
    df = df.merge(lab, on='row', how='left')
    P = np.stack([p if isinstance(p, np.ndarray) else np.full(6, np.nan)
                  for p in df.qwen_probs])
    df['qwen_score'] = pd.array(np.where(np.isnan(P[:, 0]), np.nan,
                                         np.nan_to_num(P).argmax(1)),
                                dtype='Int64')
    df['qwen_expected'] = (P * np.arange(6)).sum(1) / P.sum(1)
    return df

def boot_ci(stat, n, n_boot=1000, seed=0):
    """stat(rows) and its 95% percentile bootstrap interval over n rows."""
    rng = np.random.default_rng(seed)
    reps = [stat(rng.integers(n, size=n)) for _ in range(n_boot)]
    return stat(np.arange(n)), np.nanquantile(reps, [0.025, 0.975])

def kappa_ci(a, b, n_boot=1000, seed=0):
    """Binary kappa and its percentile bootstrap interval over rows."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    return boot_ci(lambda i: d2l.cohen_kappa(a[i], b[i]), len(a), n_boot,
                   seed)

def spearman(x, y):
    return pd.Series(x).rank().corr(pd.Series(y).rank())

ANNOT = load_annotations()
lab = ANNOT[ANNOT.qwen_score.notna()]
q, l = lab.qwen_score.astype(int).to_numpy(), lab.llama_score.to_numpy()
e = lab.qwen_expected.to_numpy()
mass = np.stack(lab.qwen_probs.to_numpy()).sum(1)
say(f'{len(lab):,} rows; probability on the six digits (a second space '
    f'counted): median {np.median(mass):.3f}, 1st percentile '
    f'{np.quantile(mass, 0.01):.3f}')
assert np.median(mass) >= 0.9, 'the label is an argmax over little mass'
SHARES = pd.DataFrame({'score >=': range(1, 6),
                       'Qwen3.8-27B': [np.mean(q >= k) for k in range(1, 6)],
                       'Llama-3-70B': [np.mean(l >= k) for k in range(1, 6)]})
print('share of the rows at or above each score:')
print(SHARES.round(4).to_string(index=False))
rho, (rho_lo, rho_hi) = boot_ci(lambda i: spearman(e[i], l[i]), len(e))
kb, (kb_lo, kb_hi) = kappa_ci(q >= THRESH_LABEL, l >= THRESH_LABEL)
qwk = d2l.quadratic_kappa(q, l)
share_l = np.mean(l >= THRESH_LABEL)  # Qwen cut at Llama's share
km = d2l.cohen_kappa(e >= np.quantile(e, 1 - share_l), l >= THRESH_LABEL)
print(f'ranking: Spearman of the expected score against Llama-3-70B\'s '
      f'score {rho:.3f} [{rho_lo:.3f}, {rho_hi:.3f}]')
say(f'labels: exact agreement {np.mean(q == l):.3f}; quadratic-weighted '
    f'kappa {qwk:.3f}; binary (score >= {THRESH_LABEL}) kappa {kb:.3f} '
    f'[{kb_lo:.3f}, {kb_hi:.3f}]; with Qwen cut at Llama\'s share '
    f'({share_l:.3f}) {km:.3f}')
print('rows: Llama-3-70B score, columns: Qwen3.8-27B score')
print(pd.crosstab(pd.Series(l, name='llama'), pd.Series(q, name='qwen'))
      .reindex(index=range(6), columns=range(6), fill_value=0).to_string())

just = []
if 'qwen_just_text' in lab:  # the pilot's justification-first answers
    n_gen = int(lab.qwen_just_text.notna().sum())
    just = lab[lab.qwen_just_score.notna()]
    print(f'\n{n_gen:,} justification-first answers, {n_gen - len(just)} '
          'without a parsable score')
    assert n_gen - len(just) <= 0.1 * n_gen, 'the score format changed'
if len(just):
    jq = just.qwen_just_score.astype(int).to_numpy()
    dq = just.qwen_score.astype(int).to_numpy()
    jk, (jk_lo, jk_hi) = kappa_ci(jq >= THRESH_LABEL, dq >= THRESH_LABEL)
    say(f'the two protocols of Qwen3.8-27B on {len(jq):,} rows: '
        f'exact agreement {np.mean(jq == dq):.3f}, quadratic-weighted '
        f'kappa {d2l.quadratic_kappa(jq, dq):.3f}, binary kappa {jk:.3f} '
        f'[{jk_lo:.3f}, {jk_hi:.3f}]; share >= {THRESH_LABEL}: digit '
        f'probabilities {np.mean(dq >= THRESH_LABEL):.4f}, justification '
        f'first {np.mean(jq >= THRESH_LABEL):.4f}')
    print('rows: digit probabilities, columns: justification first')
    print(pd.crosstab(pd.Series(dq, name='digits'),
                      pd.Series(jq, name='justified'))
          .reindex(index=range(6), columns=range(6), fill_value=0)
          .to_string())
    R['protocol'] = dict(n=len(jq), unparsable=n_gen - len(jq),
                         exact=np.mean(jq == dq),
                         qwk=d2l.quadratic_kappa(jq, dq),
                         kappa_bin=[jk, jk_lo, jk_hi],
                         share_digits=np.mean(dq >= THRESH_LABEL),
                         share_justified=np.mean(jq >= THRESH_LABEL))
R['agreement'] = dict(n=len(lab), exact=np.mean(q == l), qwk=qwk,
                      kappa_bin=[kb, kb_lo, kb_hi], kappa_matched=km,
                      spearman_expected=[rho, rho_lo, rho_hi],
                      shares=SHARES.to_dict('list'),
                      digit_mass=[np.median(mass), np.quantile(mass, 0.01)])
```

The two models use the scale very differently. Llama-3-70B gives a score of 3
or more to about 9% of the documents, Qwen3.8-27B to about 1.4%; at 2 or more
the shares are 31% and 6%. The cross-tabulation shows a shift of about one
point. Of the 1,610 documents that Llama scored 3, Qwen scored 837 as 1, 634
as 2 and 138 as 3. Yet the two order documents alike: the Spearman
correlation of Qwen's expected score with Llama's score is about 0.76, with a
narrow interval. The binary agreement at the threshold, a Cohen's kappa of
0.24, is low because the two cut their scales at different places; cutting
Qwen's expected score so that it keeps Llama's share raises the kappa to 0.65.
The disagreement is mostly one of scale, not of ranking.

We keep the rubric's own cut, a score of 3 or more on Qwen's scale, as this
section's definition of "educational". On the stricter scale that makes a
stricter filter than FineWeb-Edu's, and the threshold cells below say how much
it keeps.

The second protocol measures something else, the stability of one model's
labels. Asked to justify first, the same Qwen3.8-27B gives the same score on
only half of the test rows, mostly by moving 1s to 0s, yet agrees on the
binary decision at 3 with a kappa of 0.66. Its scores run lower: 1.05% of the
rows reach 3, against 1.80% under the digit protocol. The next cell fixes
Qwen's scores as the training labels and splits the rows.

<a id="quality-filtering-labels-choice" name="quality-filtering-labels-choice"></a>

```python
%%tab pytorch
complete = ANNOT.qwen_score.notna().all()
TRAIN_LABEL = 'qwen_score'  # always: the released labels are compared only
OTHER_LABEL = 'llama_score'
print(f'training labels: {TRAIN_LABEL}' + (
    '' if complete else
    ' (Qwen labels cover the pilot rows only: this run is a pilot)'))
if not complete:
    assert not RERUN & {'quality-results', 'quality-flags'}, (
        'regenerate edu-label-0 and edu-label-1 before the results')
    ANNOT['qwen_score'] = ANNOT.qwen_score.fillna(-1).astype(int)
ANNOT['qwen_score'] = ANNOT.qwen_score.astype(int)
SPLIT = {k: ANNOT[ANNOT.split == k].reset_index(drop=True)
         for k in ('train', 'val', 'test')}
print({k: len(v) for k, v in SPLIT.items()})
```

The small model is a frozen embedder with a linear head. `embed_docs` encodes
each document's first 512 tokens with Qwen3-Embedding-0.6B and pools as in
[Section 19.3](24_chapter_lm-02-encoders.md#sec_lm_text_embeddings): it takes the vector of the last token, pads
on the left so that the last token is always a real one, and adds no
instruction, which Qwen's embedders reserve for queries. The vectors have unit
length and are stored in 16 bits.

<a id="quality-filtering-embed-def" name="quality-filtering-embed-def"></a>

```python
%%tab pytorch
#@save
def embed_docs(texts, model_id='Qwen/Qwen3-Embedding-0.6B', max_len=512,
               batch=64, pool='last', device=None):
    """(len(texts), d) float16 unit vectors of documents under a frozen
    embedder, in input order: d2l.load_encoder and d2l.embed_texts with
    the model's padding side (left for last-token pooling), the first
    max_len tokens, batches of similar length; bf16 on a GPU, fp32 on the
    CPU."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    side = d2l._EMBEDDERS.get(model_id, {}).get(
        'padding_side', 'left' if pool == 'last' else 'right')
    model, tok = d2l.load_encoder(
        model_id, dtype=torch.bfloat16 if device == 'cuda' else torch.float32,
        device=device, padding_side=side)
    Z = d2l.embed_texts(model, tok, list(texts), pooling=pool,
                        batch_size=batch, max_len=max_len, padding_side=side)
    del model
    d2l.lm_free()
    return Z.numpy().astype(np.float16)
```

The vectors of the 22,000 labelled documents and the 20,000 stream documents
are registered, together with the released classifier's scores for the same
documents. The crawl documents' vectors cannot be hosted, so a build computes
them once and caches them locally. Two live checks guard the registered
vectors: 64 test documents are embedded again, by `embed_docs` and by the
sentence-transformers library, and both must match the registered vectors to a
cosine of 0.999.

<a id="quality-filtering-embed" name="quality-filtering-embed"></a>

```python
%%tab pytorch
EMB_KEY = 'lm-data-emb-qwen3emb-v1'
if 'quality-emb' in RERUN:
    t0 = time.time()
    annot = d2l.embed_docs(ANNOT.text, EMBEDDER, MAX_LEN)
    stream = d2l.embed_docs(S.text, EMBEDDER, MAX_LEN)
    t_emb = (time.time() - t0) / (len(ANNOT) + len(S))
    t0 = time.time()
    rel_annot = d2l.released_edu_scores(ANNOT.text)
    rel_stream = d2l.released_edu_scores(S.text)
    t_rel = (time.time() - t0) / (len(ANNOT) + len(S))
    print(f'embedded and scored {len(ANNOT) + len(S):,} documents: '
          f'{1e3 * t_emb:.1f} and {1e3 * t_rel:.1f} ms each, {d2l.lm_peak()}')
    arrays = dict(annot_rows=ANNOT.row.to_numpy(), annot=annot,
                  stream_ids=S.id.to_numpy().astype(str), stream=stream,
                  released_annot=rel_annot, released_stream=rel_stream,
                  ms_per_doc=np.array([1e3 * t_emb, 1e3 * t_rel]))
    def write(path):
        members = {}
        for k, v in arrays.items():
            buf = io.BytesIO()
            np.save(buf, v, allow_pickle=False)
            members[k + '.npy'] = buf.getvalue()
        d2l.lm_write_zip(path, members)
    d2l.lm_save_rerun(ARTIFACTS['quality-emb'][1], write)
EMB = dict(np.load(d2l.lm_artifact(
    EMB_KEY, ARTIFACTS['quality-emb'][1] if 'quality-emb' in RERUN
    else None)))
assert (EMB['annot_rows'] == ANNOT.row.to_numpy()).all()
assert (EMB['stream_ids'] == S.id.to_numpy().astype(str)).all()

n_check = 16 if SMALL else 64  # live: our vectors and sentence-transformers
texts = SPLIT['test'].text[:n_check].tolist()
live = d2l.embed_docs(texts, EMBEDDER, MAX_LEN).astype(np.float32)
reg = EMB['annot'][ANNOT.index[ANNOT.split == 'test'][:n_check]].astype(
    np.float32)
st = SentenceTransformer(EMBEDDER, revision=pins[EMBEDDER],
                         device='cuda' if GPU else 'cpu',
                         model_kwargs=dict(dtype=DTYPE))
st.max_seq_length = MAX_LEN
oracle = st.encode(texts, batch_size=16, normalize_embeddings=True)
del st
d2l.lm_free()
cos_reg, cos_st = (np.sum(live * x, 1) / np.linalg.norm(x, axis=1)
                   / np.linalg.norm(live, axis=1) for x in (reg, oracle))
say(f'{n_check} test texts, cosine of embed_docs to the registered '
    f'vectors: min {cos_reg.min():.4f}; to sentence-transformers: min '
    f'{cos_st.min():.4f}')
assert SMALL or min(cos_reg.min(), cos_st.min()) >= 0.999

C0_EMB_CACHE = pathlib.Path('..', 'data', 'lm', 'c0', 'emb-qwen3emb-v1.npz')
C0_SHA = [hashlib.sha256(d.text.encode('utf-8')).hexdigest() for d in C0]
C0_EMB_KEY = f'{EMBEDDER}@{pins[EMBEDDER]} max_len={MAX_LEN} pool=last'
cache = dict(np.load(C0_EMB_CACHE)) if C0_EMB_CACHE.exists() else {}
if cache and str(cache.get('made_by', '')) != C0_EMB_KEY:
    print(f'{C0_EMB_CACHE} was made by {cache.get("made_by")}: discarded')
    cache = {}
have = dict(zip(cache.get('sha256', []), cache.get('emb', [])))
missing = [i for i, h in enumerate(C0_SHA) if h not in have]
if missing and GPU:  # the c0 vectors: never hosted (rule P1), cached here
    t0 = time.time()
    Z = d2l.embed_docs([C0[i].text for i in missing], EMBEDDER, MAX_LEN)
    have.update(zip([C0_SHA[i] for i in missing], Z))
    np.savez(C0_EMB_CACHE, sha256=np.array(list(have)),
             emb=np.stack(list(have.values())), made_by=np.array(C0_EMB_KEY))
    print(f'embedded {len(missing):,} c0 documents in '
          f'{time.time() - t0:.0f} s (cached in {C0_EMB_CACHE})')
    missing = []
C0_EMB = None if missing else np.stack([have[h] for h in C0_SHA])
print('c0 vectors:', f'{len(C0):,} from the local cache or this run'
      if C0_EMB is not None else
      f'{len(missing):,} of {len(C0):,} not cached and no GPU: c0 scores '
      'are read from the registered flags')
```

Both match to a cosine of 0.9998 or better. The other line of the output
matters as well: 29 of the 64 texts are longer than 512 tokens, so our
classifier, like the released one, judges a long document by its beginning.

On fixed vectors the classifier is a linear model and trains in seconds.
`fit_quality_head` fits either a regression on the score, as the released
classifier does, or a logistic regression on the binary label "score at least
3", the two-class case of the softmax regression of [Section 3.1](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax).
Both use full-batch AdamW, starting from zero weights and the best constant.
`HashedBagClassifier` is the model of fastText (Joulin et al., 2017), the
classifier that DCLM used, written in PyTorch. The word unigrams and bigrams of
a document are hashed into a table of about a million embeddings, their
vectors are averaged, and the average is mapped to a logit. It needs neither a
GPU nor a pretrained model, which makes it the path for a reader without
either.

<a id="quality-filtering-heads-def" name="quality-filtering-heads-def"></a>

```python
%%tab pytorch
#@save
def fit_quality_head(X, y, kind='regression', epochs=200, lr=1e-3,
                     weight_decay=0.0, seed=0):
    """A linear head on fixed features, full-batch AdamW: kind='regression'
    fits the score by squared error, kind='logistic' a 0/1 label by
    logistic loss. Starts at zero weights and the best constant; returns
    the nn.Linear and the loss per epoch."""
    if kind not in ('regression', 'logistic'):
        raise ValueError(f'kind is regression or logistic, not {kind!r}')
    torch.manual_seed(seed)
    X = torch.as_tensor(np.array(X, dtype=np.float32))
    y = torch.as_tensor(np.array(y, dtype=np.float32))
    head = nn.Linear(X.shape[1], 1)
    with torch.no_grad():
        head.weight.zero_()
        m = y.mean()
        head.bias.fill_(m if kind == 'regression' else
                        torch.logit(m.clamp(1e-6, 1 - 1e-6)))
    loss_fn = (nn.MSELoss() if kind == 'regression'
               else nn.BCEWithLogitsLoss())
    opt = torch.optim.AdamW(head.parameters(), lr=lr,
                            weight_decay=weight_decay)
    losses = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(head(X)[:, 0], y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return head, losses

#@save
class HashedBagClassifier(nn.Module):
    """fastText's classifier: word n-grams of the lower-cased,
    whitespace-split text, hashed into num_buckets rows (zlib.crc32) of an
    embedding table, averaged, and mapped to num_outputs logits."""
    def __init__(self, num_buckets=2**20, dim=64, ngrams=(1, 2),
                 num_outputs=1):
        super().__init__()
        self.num_buckets, self.ngrams = num_buckets, tuple(ngrams)
        self.bag = nn.EmbeddingBag(num_buckets, dim, mode='mean',
                                   sparse=True)
        self.out = nn.Linear(dim, num_outputs)
        nn.init.uniform_(self.bag.weight, -1 / dim, 1 / dim)  # as fastText
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def hash_ids(self, text):
        import zlib
        w = text.lower().split()
        return [zlib.crc32(' '.join(w[i:i + n]).encode('utf-8'))
                % self.num_buckets for n in self.ngrams
                for i in range(len(w) - n + 1)]

    def featurize(self, texts):
        """(ids, offsets) of a batch of texts for nn.EmbeddingBag."""
        ids = [self.hash_ids(t) for t in texts]
        offsets = np.cumsum([0] + [len(x) for x in ids[:-1]])
        return (torch.tensor([i for x in ids for i in x], dtype=torch.long),
                torch.tensor(offsets, dtype=torch.long))

    def forward(self, ids, offsets):
        return self.out(self.bag(ids, offsets))
```

The next cell trains the two heads on the training rows and the bag on their
texts, and reads the released classifier's registered scores. Each classifier
gets its own threshold $t^\ast$, the one with the best F1 on the validation rows;
the test rows serve only for the final numbers. Choosing the threshold on the
test labels would report the best of 400 tries as if it were a single one. The
validation and test rows are the released classifier's own hold-out, which we
reproduced from its training code (a stratified 90/10 split with seed 42; the
reproduced hold-out gives the confusion matrix on the classifier's card up to
rounding), so the comparison is out of sample for the released classifier too.

<a id="quality-filtering-heads" name="quality-filtering-heads"></a>

```python
%%tab pytorch
def best_threshold(y, s, name=''):
    """The score threshold with the largest F1 (keep s >= t) on (y, s),
    among quantiles of s that keep 0.5% to 99% of the rows."""
    cand = np.unique(np.quantile(s, np.linspace(0.01, 0.995, 400)))
    f1 = [d2l.binary_f1(y, s >= t) for t in cand]
    i = int(np.argmax(f1))
    if i in (0, len(cand) - 1):
        print(f'WARNING: {name} t* is at the edge of the search grid')
    return float(cand[i])

def train_bag(texts, y, epochs=15, lr=0.5, batch=32, seed=0):
    """SGD on the hashed bag, summed loss (a step per document, as
    fastText), the rate decaying linearly to zero."""
    torch.manual_seed(seed)
    bag = d2l.HashedBagClassifier()
    feats = [torch.tensor(bag.hash_ids(t), dtype=torch.long) for t in texts]
    y = torch.as_tensor(np.asarray(y), dtype=torch.float32)
    opt = torch.optim.SGD(bag.parameters(), lr=lr)
    steps, step = epochs * math.ceil(len(texts) / batch), 0
    for _ in range(epochs):
        for b in torch.randperm(len(texts)).split(batch):
            for g in opt.param_groups:
                g['lr'] = lr * (1 - step / steps)
            ids = torch.cat([feats[i] for i in b])
            offsets = torch.tensor(np.cumsum([0] + [len(feats[i])
                                                   for i in b[:-1]]))
            loss = F.binary_cross_entropy_with_logits(
                bag(ids, offsets)[:, 0], y[b], reduction='sum')
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    return bag

def bag_scores(bag, texts, batch=256):
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(bag(*bag.featurize(
            texts[i:i + batch]))[:, 0]).numpy()
                               for i in range(0, len(texts), batch)])

X = {k: torch.tensor(EMB['annot'][(ANNOT.split == k).to_numpy()],
                     dtype=torch.float32) for k in SPLIT}
X['stream'] = torch.tensor(EMB['stream'], dtype=torch.float32)
Y = {k: SPLIT[k][TRAIN_LABEL].to_numpy() for k in SPLIT}
t0 = time.time()
reg_head, reg_loss = d2l.fit_quality_head(X['train'], Y['train'],
                                          'regression', epochs=500, lr=1e-2)
log_head, log_loss = d2l.fit_quality_head(
    X['train'], Y['train'] >= THRESH_LABEL, 'logistic', epochs=500, lr=1e-2)
print(f'heads: {time.time() - t0:.0f} s; final training loss: regression '
      f'{reg_loss[-1]:.3f} (MSE), logistic {log_loss[-1]:.3f}')
t0 = time.time()
bag = train_bag(SPLIT['train'].text.tolist(), Y['train'] >= THRESH_LABEL)
print(f'hashed bag: {time.time() - t0:.0f} s on the CPU')
released = {k: EMB['released_annot'][(ANNOT.split == k).to_numpy()]
            for k in SPLIT} | {'stream': EMB['released_stream']}
with torch.no_grad():
    SCORES = {'regression head': {k: reg_head(x)[:, 0].numpy()
                                  for k, x in X.items()},
              'logistic head': {k: torch.sigmoid(log_head(x)[:, 0]).numpy()
                                for k, x in X.items()}}
t0 = time.time()
SCORES['hashed bag'] = {k: bag_scores(bag, SPLIT[k].text.tolist())
                        for k in SPLIT}
bag_ms = 1e3 * (time.time() - t0) / len(ANNOT)
SCORES['hashed bag']['stream'] = bag_scores(bag, S.text.tolist())
SCORES['released'] = released
T_STAR = {m: best_threshold(Y['val'] >= THRESH_LABEL, s['val'], m)
          for m, s in SCORES.items()}
say('thresholds t* (best validation F1):',
    ', '.join(f'{m} {t:.3f}' for m, t in T_STAR.items()))

n_live = 16 if SMALL else 2000  # the released classifier, live
live = d2l.released_edu_scores(SPLIT['test'].text[:n_live].tolist())
gap = np.abs(live - released['test'][:n_live])
print(f'released classifier live on {n_live} test rows: largest difference '
      f'to the registered scores {gap.max():.3f}')
assert gap.max() < (0.05 if GPU else 0.1)
R['thresholds'] = T_STAR
```

The thresholds already say something. The regression head's $t^\ast$ is about
1.6, far below the label's 3. Each document has one label, but a linear head
on a frozen vector cannot tell every document apart, and under squared loss it
predicts the mean score of the documents it confuses with one another. With
only 1.4% of the labels at 3 or more, a group of such documents hardly ever
has a mean near 3. The head's predictions bunch between 0 and 2, and its
threshold has to be read on that scale. The released
classifier, trained on Llama's more generous scale, gets a threshold of about
2.9 against Qwen's labels. The last line checks the released classifier live
on the 2,000 test rows: its scores differ from the registered ones by at most
0.016.

The table compares the four classifiers on the test rows. The second half of
it has an F1 and an AUC against each labeller's binary label, and an
interval for the F1 against Qwen's.

<a id="quality-filtering-clf-table" name="quality-filtering-clf-table"></a>

```python
%%tab pytorch
MAIN = 'regression head'  # "our classifier" from here on
test, rows, correct = SPLIT['test'], [], {}
n_params = {'regression head': EMB['annot'].shape[1] + 1,
            'logistic head': EMB['annot'].shape[1] + 1,
            'hashed bag': sum(p.numel() for p in bag.parameters()),
            'released': 109_483_009}
ms = {'regression head': EMB['ms_per_doc'][0],
      'logistic head': EMB['ms_per_doc'][0], 'hashed bag': bag_ms,
      'released': EMB['ms_per_doc'][1]}
for m, s in SCORES.items():
    pred = s['test'] >= T_STAR[m]
    row = dict(classifier=m, threshold=T_STAR[m],
               retained=pred.mean(), params=n_params[m], ms_per_doc=ms[m])
    for lab in (TRAIN_LABEL, OTHER_LABEL):
        y = test[lab].to_numpy() >= THRESH_LABEL
        row[f'F1 {lab}'] = d2l.binary_f1(y, pred)
        row[f'AUC {lab}'] = d2l.rank_auc(y, s['test'])
    if m in ('regression head', 'released'):
        ref = TRAIN_LABEL if m != 'released' else 'llama_score'
        row['MAE'] = np.mean(np.abs(s['test'] - test[ref].to_numpy()))
    correct[m] = pred == (test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL)
    rows.append(row)
y = test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL
pred = {m: s['test'] >= T_STAR[m] for m, s in SCORES.items()}
rng = np.random.default_rng(0)
boot = {m: [] for m in pred} | {'diff': []}
for _ in range(2000):  # resample rows, every classifier on the same rows
    i = rng.integers(len(y), size=len(y))
    for m, p in pred.items():
        boot[m].append(d2l.binary_f1(y[i], p[i]))
    boot['diff'].append(boot[MAIN][-1] - boot['released'][-1])
for row in rows:  # each test F1 on the training labels with its interval
    row['F1 lo'], row['F1 hi'] = np.quantile(boot[row['classifier']],
                                             [0.025, 0.975])
CLF = pd.DataFrame(rows)
say(f'{len(test):,} test rows (parameters: the trained part; the heads '
    f'also run the frozen {EMBEDDER}; F1 lo/hi: bootstrap interval of '
    f'F1 {TRAIN_LABEL})')
wide = CLF.round(3).rename(columns=lambda c: c.replace('_score', ''))
left = ['classifier', 'threshold', 'retained', 'params', 'ms_per_doc', 'MAE']
print(wide[left].to_string(index=False))
print(wide[[c for c in wide if c not in left[1:]]].to_string(index=False))
d_f1 = d2l.binary_f1(y, pred[MAIN]) - d2l.binary_f1(y, pred['released'])
lo, hi = np.quantile(boot['diff'], [0.025, 0.975])
acc = d2l.paired_bootstrap(correct[MAIN], correct['released'])
say(f'{MAIN} minus released, on {TRAIN_LABEL}: F1 {d_f1:+.3f} '
    f'[{lo:+.3f}, {hi:+.3f}] (paired bootstrap over rows); accuracy '
    f'{acc.mean:+.3f} [{acc.ci[0]:+.3f}, {acc.ci[1]:+.3f}]')
R['classifiers'] = CLF.drop(columns='ms_per_doc').to_dict('records')
R['f1_diff'] = [d_f1, lo, hi]
```

The test rows hold only 36 positives among 2,000, so every F1 carries an
interval about 0.12 wide on either side, and the table has to be read with
it. Against Qwen's labels the regression head reaches an F1 of 0.44 and the
logistic head 0.56; their intervals overlap, and we do not rank them. The
hashed bag is clearly worse, at 0.26. The area under the ROC curve, which
asks only whether positives score above negatives, is easier to read: the
three embedding classifiers all reach about 0.98, the bag 0.90. The trained
part of our heads is 1,025 numbers on top of a frozen 0.6B-parameter
embedder; the bag's 67 million parameters are almost all its hash table; the
released classifier's 109 million are a frozen encoder and a small head. The
embedder is the slow part, a few milliseconds per document on a GPU and
several times the released classifier's smaller encoder.

The comparison that matters is our head against the released classifier. The
paired bootstrap over test rows gives an F1 difference of $-0.02$ with an
interval from $-0.14$ to $+0.09$, and no difference in accuracy. On Qwen's
labels, a classifier trained on Llama's labels does as well as one trained on
Qwen's, which is what a shared ranking predicts: each threshold absorbs its
labeller's scale. On Llama's labels the released classifier is ahead (an F1
of 0.54 against 0.42), as it should be on the labels it learned.

#### Label Noise and the F1 Ceiling <a id="subsec_lm_quality_ceiling" name="subsec_lm_quality_ceiling"></a>

How high could any classifier score on these labels? The labels are noisy, and
a classifier that knew the truth would still be marked wrong wherever the
labeller was. Two short derivations make this precise.

Write $\pi$ for the share of positive labels, $\textrm{TPR}$ for the share of
positives that the classifier keeps (its recall), and $\rho$ for the share of
all documents it keeps, the *retained fraction*. The kept positives make up a
share $\pi\\,\textrm{TPR}$ of all documents, so the precision is
$\pi\\,\textrm{TPR}/\rho$, and the harmonic mean of precision $P$ and recall
$R$ simplifies to

$$
\textrm{F1} = \frac{2PR}{P + R}
= \frac{2\\,(\pi\\,\textrm{TPR}/\rho)\\,\textrm{TPR}}{\textrm{TPR}\\,(\pi + \rho)/\rho}
= \frac{2\pi\\,\textrm{TPR}}{\pi + \rho}.
$$

<p align="right">(20.2.1)</p>

<a id="eq_lm_quality_f1_retention" name="eq_lm_quality_f1_retention"></a>

The F1 depends on the threshold only through the recall and the retained
fraction. At a fixed recall it falls as the filter keeps more, and the best a
filter can do is to keep exactly the positives, $\rho = \pi$ with
$\textrm{TPR} = 1$.

Now let each document have a true label $y^\ast$, positive with probability
$\pi^\ast$, and let the labeller flip it with probability $\eta$ in either
direction, independently of the document. A classifier that predicts $y^\ast$
perfectly keeps the true positives, and a share $1 - \eta$ of them carries a
positive label, so its precision against the labels is $1 - \eta$. Its recall
is the share of positive labels that belong to true positives:

$$
R\_{\max} = \frac{\pi^\ast(1-\eta)}{\pi^\ast(1-\eta) + (1-\pi^\ast)\\,\eta},
\qquad
\textrm{F1}\_{\max} = \frac{2\\,(1-\eta)\\,R\_{\max}}{(1-\eta) + R\_{\max}}.
$$

<p align="right">(20.2.2)</p>

<a id="eq_lm_quality_f1_ceiling" name="eq_lm_quality_f1_ceiling"></a>

No classifier does better against these labels: the flips do not depend on
the document, so nothing in the document can predict them. The recall is
where a rare class suffers. Its denominator adds the negatives flipped to
positive, $(1-\pi^\ast)\eta$, to the true positives, $\pi^\ast(1-\eta)$, and when
positives are 1% of the documents, a flip rate of 0.5% already makes a third
of the positive labels flipped negatives that no classifier can find.

To use the ceiling we need $\eta$. Two annotations of the same documents that
flip independently, symmetrically and at the same rate disagree with
probability $d = 2\eta(1-\eta)$, so $\eta = (1 - \sqrt{1 - 2d})/2$, and the
observed share of positives, $\pi^\ast(1 - 2\eta) + \eta$, then gives $\pi^\ast$.
The same model makes a prediction that can be checked before any estimate:
both annotations have the same expected share of positives. We have two
candidates for the second annotation, and the check applies to both. Llama's
labels fail it by a wide margin, 9.1% positive against Qwen's 1.4%, a
difference of scale rather than of noise. Qwen's own justification-first
answers on the test rows fail it as well, less obviously: 1.05% positive
against 1.80% under the digit protocol. The ceiling that the cell computes
from them is therefore the value under a symmetric model that our data do not
support, and we read it beside a number that needs no model of the noise: the
F1 of one protocol scored against the other. The symmetric estimate is also
optimistic. Errors that both protocols of one model share are invisible to it,
so the true ceiling is lower. A classifier above the ceiling would therefore
be a warning sign: it would mean that the flips do depend on the document, and
that the classifier has learned its labeller's systematic errors.

The cell checks the identity at 50 thresholds and the ceiling against a
simulation of a million documents, then estimates $\eta$ and the ceiling.

<a id="quality-filtering-ceiling" name="quality-filtering-ceiling"></a>

```python
%%tab pytorch
def f1_ceiling(pi, eta):
    """F1 against noisy labels of a perfect classifier of the true label:
    precision 1 - eta, recall pi(1 - eta) / (pi(1 - eta) + (1 - pi) eta)."""
    p = 1 - eta
    r = pi * (1 - eta) / (pi * (1 - eta) + (1 - pi) * eta)
    return 2 * p * r / (p + r)

s, y = SCORES[MAIN]['test'], test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL
gap = 0.0
for t in np.quantile(s, np.linspace(0.02, 0.98, 50)):  # D1, the identity
    pred = s >= t
    pi, rho, tpr = y.mean(), pred.mean(), pred[y].mean()
    gap = max(gap, abs(d2l.binary_f1(y, pred) - 2 * pi * tpr / (pi + rho)))
print(f'F1 = 2 pi TPR / (pi + rho) at 50 thresholds: largest gap {gap:.1e}')
assert gap < 1e-12

rng, n, rows = np.random.default_rng(0), 10**6, []
for eta in (0.02, 0.05, 0.10):  # D2: closed form against simulation
    pi_true = 0.0926  # the released classifier card's share of scores >= 3
    truth = rng.random(n) < pi_true
    noisy = truth ^ (rng.random(n) < eta)
    prec, rec = noisy[truth].mean(), truth[noisy].mean()
    r_cf = pi_true * (1 - eta) / (pi_true * (1 - eta) + (1 - pi_true) * eta)
    se_p, se_r = (math.sqrt(v * (1 - v) / k) for v, k in (
        (1 - eta, truth.sum()), (r_cf, noisy.sum())))
    ok = abs(prec - (1 - eta)) < 3 * se_p and abs(rec - r_cf) < 3 * se_r
    rows.append(dict(eta=eta, closed_form=f1_ceiling(pi_true, eta),
                     simulated=2 * prec * rec / (prec + rec), within_3se=ok))
print(pd.DataFrame(rows).round(4).to_string(index=False))
assert all(r['within_3se'] for r in rows)

# the second annotation: the same labeller's justification-first scores
q1, q2 = dq >= THRESH_LABEL, jq >= THRESH_LABEL  # on the test rows
def implied(i):
    """eta from the disagreement d = 2 eta (1 - eta), the true prior from
    the observed one, and the ceiling they give."""
    d = np.mean(q1[i] != q2[i])
    eta = (1 - math.sqrt(max(1 - 2 * d, 0))) / 2
    pi_obs = np.mean(np.r_[q1[i], q2[i]])
    pi_true = (pi_obs - eta) / (1 - 2 * eta)
    return eta, f1_ceiling(pi_true, eta)
eta, ceil = implied(np.arange(len(q1)))
rng = np.random.default_rng(0)
boot = np.array([implied(rng.integers(len(q1), size=len(q1)))
                 for _ in range(1000)])
(eta_lo, ceil_lo), (eta_hi, ceil_hi) = np.quantile(boot, [0.025, 0.975], 0)
say(f'the two protocols disagree on {np.mean(q1 != q2):.4f} of '
    f'{len(q1):,} test rows: eta {eta:.4f} [{eta_lo:.4f}, {eta_hi:.4f}], '
    f'ceiling F1 {ceil:.3f} [{ceil_lo:.3f}, {ceil_hi:.3f}]')
p_q, p_l = (np.mean(ANNOT[c].to_numpy() >= THRESH_LABEL)
            for c in ('qwen_score', 'llama_score'))
say('equal symmetric noise implies equal shares of positives; '
    f'Qwen3.8-27B {p_q:.3f} against Llama-3-70B {p_l:.3f}; on the test '
    f'rows, digit protocol {q1.mean():.4f} against justification first '
    f'{q2.mean():.4f}')
up, down = int((q1 & ~q2).sum()), int((~q1 & q2).sum())
n_dis = up + down  # two-sided binomial test of an even split
p_split = min(1.0, 2 * sum(math.comb(n_dis, k) for k in range(
    min(up, down) + 1)) / 2**n_dis)
say(f'of the {n_dis} disagreements, {up} have digits >= 3 and justification '
    f'first < 3, {down} the reverse: an even split gives one this uneven '
    f'with probability {p_split:.4f}')
pp_f1 = lambda i: 2 * np.sum(q1[i] & q2[i]) / (q1[i].sum() + q2[i].sum())
rng2 = np.random.default_rng(1)
pp_lo, pp_hi = np.quantile([pp_f1(rng2.integers(len(q1), size=len(q1)))
                            for _ in range(1000)], [0.025, 0.975])
PP_F1 = pp_f1(np.arange(len(q1)))
say(f'one protocol scored against the other (no noise model): F1 2 x '
    f'{int(np.sum(q1 & q2))} / ({int(q1.sum())} + {int(q2.sum())}) = '
    f'{PP_F1:.3f} [{pp_lo:.3f}, {pp_hi:.3f}]')
f1s = CLF.set_index('classifier')[f'F1 {TRAIN_LABEL}']
say('measured test F1:', ', '.join(f'{m} {v:.3f}' for m, v in f1s.items()),
    '| all below the symmetric-model ceiling:', bool((f1s < ceil).all()),
    '| all below the protocol F1:', bool((f1s < PP_F1).all()))
R['ceiling'] = dict(identity_gap=gap, simulation=rows,
                    eta=[eta, eta_lo, eta_hi], f1=[ceil, ceil_lo, ceil_hi],
                    second='justification first', below=bool((f1s < ceil)
                                                             .all()))
```

The identity holds to rounding error, and the closed form agrees with the
simulation at three noise levels. The two protocols disagree on 19 of the
2,000 test rows, which under the symmetric model gives $\eta \approx 0.005$
and a ceiling F1 of about 0.80, with an interval from 0.68 to 0.89. The
disagreements themselves reject that model. In 17 of the 19, the digit
protocol scores 3 or more and the justification-first protocol less; if the
two directions were equally likely, a split at least this uneven would occur
less than once in a thousand. The number that needs no noise model comes from
the cross-tabulation of the two protocols printed earlier: 36 positives under
the digit protocol, 21 under the justification-first protocol, 19 under both.
One protocol scored against the other therefore reaches an F1 of
$2 \cdot 19 / (36 + 21) \approx 0.67$, which says how well Qwen3.8-27B
reproduces its own labels when it is asked a second way. All four classifiers
are below the 0.80, and their F1 values, 0.26 to 0.56, are below the 0.67 as
well, although the logistic head's interval, which reaches 0.68, does not
exclude it. Label noise thus accounts for part of the classifiers' errors,
and with 36 positives no estimate of it is precise. An exercise asks for the
ceiling under asymmetric noise.

### Choosing a Threshold <a id="subsec_lm_quality_threshold" name="subsec_lm_quality_threshold"></a>

A threshold turns a score into a decision, and the right one depends on what
the corpus is for. On the validation rows, $t^\ast$ maximizes the F1, which
weighs precision and recall alike. Read through
[Eq. 20.2.1](#eq_lm_quality_f1_retention), every threshold is also a retained
fraction, and the retained fraction is what a pretraining run cares about:
multiplied by the size of the crawl, it gives the tokens left to train on. A
run limited by data, which would otherwise repeat its tokens
([Section 21.6](24_chapter_lm-04-pretraining.md#sec_lm_budgets)), should keep more and accept a lower precision. A
run limited by compute, which will never read all of its data anyway, can
afford a high threshold and spend its steps on the best documents. The cell
plots precision, recall and F1 against the retained fraction on the test
rows, converts each classifier's $t^\ast$ into the shares of stream documents
and tokens it keeps, and sweeps the regression head's cut.

<a id="quality-filtering-threshold" name="quality-filtering-threshold"></a>

```python
%%tab pytorch
fig, axes = d2l.plt.subplots(1, 3, figsize=(10, 3), sharey=True)
y = test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL
rho_max = max(np.mean(SCORES[m]['test'] >= T_STAR[m]) for m in SCORES)
xmax = min(1.0, max(0.4, rho_max + 0.1))  # every t* marker in view
curves = {}
for m in ('regression head', 'hashed bag', 'released'):
    s = SCORES[m]['test']
    ts = np.quantile(s, np.linspace(0.01, 0.995, 120))
    pred = s[None] >= ts[:, None]
    tp = (pred & y).sum(1)
    curves[m] = dict(rho=pred.mean(1), precision=tp / np.maximum(
        pred.sum(1), 1), recall=tp / y.sum(),
        f1=2 * tp / (y.sum() + pred.sum(1)))
for ax, metric in zip(axes, ('precision', 'recall', 'f1')):
    d2l.plot([c['rho'] for c in curves.values()],
             [c[metric] for c in curves.values()], 'retained fraction',
             metric if metric != 'f1' else 'F1', legend=list(curves)
             if metric == 'recall' else None, xlim=[0, xmax], axes=ax,
             fmts=('-', '--', ':'), legend_loc='lower right')
    for i, m in enumerate(curves):  # each classifier's t*, chosen on val
        s = SCORES[m]['test'] >= T_STAR[m]
        v = dict(precision=y[s].mean(), recall=s[y].mean(),
                 f1=d2l.binary_f1(y, s))[metric]
        ax.plot(s.mean(), v, 'o', color=f'C{i}')
d2l.plt.show()

tokens = S.token_count.to_numpy()  # GPT-2 tokens, as released
print(f'on the {len(S):,}-document stream (FineWeb-Edu kept 7.26% of this '
      'dump):')
rows = []
for m in ('regression head', 'logistic head', 'hashed bag', 'released'):
    keep = SCORES[m]['stream'] >= T_STAR[m]
    rows.append(dict(classifier=m, documents=keep.mean(),
                     tokens=tokens[keep].sum() / tokens.sum()))
keep = np.round(np.clip(SCORES['released']['stream'], 0, 5)) >= 3
rows.append(dict(classifier='released, int_score >= 3 (FineWeb-Edu)',
                 documents=keep.mean(), tokens=tokens[keep].sum()
                 / tokens.sum()))
RETAIN = pd.DataFrame(rows)
print(RETAIN.round(4).to_string(index=False))
yt = test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL
rows = []  # the cut on our head's predicted score: what it keeps and finds
for t in sorted({1.0, 1.5, 2.0, 2.5, 3.0, round(T_STAR[MAIN], 3)}):
    keep, pred = SCORES[MAIN]['stream'] >= t, SCORES[MAIN]['test'] >= t
    rows.append(dict(cut=t, documents=keep.mean(),
                     tokens=tokens[keep].sum() / tokens.sum(),
                     precision=yt[pred].mean() if pred.any() else np.nan,
                     recall=pred[yt].mean(), F1=d2l.binary_f1(yt, pred)))
SWEEP = pd.DataFrame(rows)
say(f'{MAIN}, keep a document whose predicted score is at least the cut '
    f'(t* = {T_STAR[MAIN]:.3f}); stream shares, test precision and recall '
    f'against {TRAIN_LABEL} >= {THRESH_LABEL}:')
print(SWEEP.round(4).to_string(index=False))
print(f'of 1e12 tokens of such a dump, {MAIN} keeps about '
      f'{1e12 * RETAIN.tokens[0]:.2g}')
R['retention'] = RETAIN.to_dict('records')
R['sweep'] = SWEEP.to_dict('records')
```

Look at the retained shares first. FineWeb-Edu's own rule, the released
classifier's rounded score at least 3, keeps 7.1% of our stream's documents
and about 10% of its tokens, close to the 7.26% of documents that FineWeb-Edu
kept of the whole dump. Our head at $t^\ast$ keeps about 3% of the documents and
about 5% of the tokens, roughly half of FineWeb-Edu's tokens. This is the
strict scale at work: a score of 3 is several times rarer on Qwen's scale than
on Llama's, and a filter that looks for it keeps less. The token shares exceed
the document shares because the kept documents are longer than average.

The sweep shows the trade. A cut at 1.5 keeps 5% of the documents and finds
92% of the educational test rows, at a precision of 0.27; $t^\ast$ keeps 3% at a
recall of 0.67; a cut at 2.0 keeps 0.3% at a precision of 0.64 but finds only
a fifth of the positives. At 2.5 and above the head keeps nothing at all, for
the reason we met with $t^\ast$: its predictions never reach the label's own
threshold. Of a trillion tokens of such a dump, $t^\ast$ keeps about 50 billion.
A run that needs more tokens moves the cut down and accepts that most of what
it adds is, by the rubric, not educational.

The manifest therefore stores the score, not the decision. `lm-c1-docs-v1`
records each crawl document's predicted score to three decimals, and the
threshold is a parameter of its stage, so [Section 20.4](#sec_lm_data_mixtures) can
weight bands of the score as separate sources without labelling anything
again.

### Auditing Removals <a id="subsec_lm_quality_audit" name="subsec_lm_quality_audit"></a>

A filter that removes 97% of the documents will remove some kinds of pages
more than others, and an audit asks which. It has two parts, a table of
removal rates by group, each with an interval, and a reading of removed
documents. We form three groupings. The country-code domain (.uk, .au, .in and
others, against .com) is a proxy for the variety of English, and a weak one:
much British writing lives on .com, and a .in domain says where a site is
registered, not who wrote it. The host class sorts hosts, by rules on their
names, into edu_gov, wiki, forum, news, blog, shop and other. The six
FineWeb-2 languages enter under the rules only, because the classifier was
trained on English and has nothing to say about Thai. All of it is measured
on FineWeb's output, so the audit cannot see what FineWeb's own filters and
deduplication removed before the stream was drawn.

The intervals need care. Documents from one site are alike: they share
templates, authors and topics, and a filter tends to decide them alike. A
bootstrap that resamples documents treats 3,000 pages of one site as 3,000
samples and reports an interval far too narrow. `audit_removals` resamples
whole registered domains within each group, a *cluster bootstrap*, and marks
groups with fewer than 100 documents or fewer than 10 domains as too few to
report.

<a id="quality-filtering-audit-def" name="quality-filtering-audit-def"></a>

```python
%%tab pytorch
#@save
def audit_removals(df, keep, by, ref=None, n_boot=2000, cluster=None,
                   seed=0):
    """Removal rate per group of df[by] with a 95% percentile bootstrap
    interval, resampling whole clusters (df[cluster], e.g. the registered
    domain; each row its own cluster if None) within each group; with ref,
    the difference of each group's rate to ref's and its interval. keep is
    a boolean array or a column name. Groups with fewer than 100 rows or
    10 clusters are marked too_few."""
    removed = ~np.asarray(df[keep] if isinstance(keep, str) else keep,
                          dtype=bool)
    groups = df[by].to_numpy()
    clusters = (df[cluster].to_numpy() if cluster is not None
                else np.arange(len(df)))
    rng, reps, rows = np.random.default_rng(seed), {}, []
    for g in sorted(set(groups)):
        m = groups == g
        cl = pd.factorize(clusters[m])[0]
        G = cl.max() + 1
        r = np.bincount(cl, removed[m], G)
        n = np.bincount(cl, minlength=G)
        draws = rng.integers(G, size=(n_boot, G))
        reps[g] = r[draws].sum(1) / n[draws].sum(1)
        lo, hi = np.quantile(reps[g], [0.025, 0.975])
        rows.append(dict(group=g, n=int(m.sum()), n_clusters=int(G),
                         removal=r.sum() / n.sum(), lo=lo, hi=hi))
    out = pd.DataFrame(rows)
    if ref is not None:
        base = out.set_index('group').removal[ref]
        out['diff'] = out.removal - base
        d = np.array([np.quantile(reps[g] - reps[ref], [0.025, 0.975])
                      for g in out.group])
        out['diff_lo'], out['diff_hi'] = d[:, 0], d[:, 1]
    out['too_few'] = (out.n < 100) | (out.n_clusters < 10)
    return out
```

The cell applies three decisions to the stream: the rules alone, our
classifier alone at $t^\ast$, and both. For each group it reports the removal
rate and its difference to the reference group, .com for the country codes
and "other" for the host classes, with a cluster-bootstrap interval. It
repeats the audit on two halves of the stream, split by registered domain so
that no site appears in both, and keeps a finding only if its sign is the same
in both halves. The claim under test is the one an audit exists for: that the
combined filter removes some group at a rate that differs from the reference
by more than the interval, and that the classifier contributes to the
difference beyond the rules. That second part is read from the classifier-alone
arm. On FineWeb's output the rules remove so little that the classifier-alone
and combined arms nearly coincide.

Why should anyone care which groups lose more? A filter keyed on a
classifier's score is a covariate shift by construction: it changes the
distribution of the inputs a model trains on, in the direction of whatever the
classifier was trained to prefer ([Section 3.6](08_chapter_linear-classification-02-environment-and-distribution-shift.md#sec_environment-and-distribution-shift)).
Gururangan et al. (2022) found that the filter used for GPT-3, a classifier
trained to tell curated text from random web pages, preferred articles from
the newspapers of American high schools in larger, wealthier and more urban
areas. Dodge et al. (2021) found that C4's list of banned words removed
disproportionately much text in African-American and Hispanic-aligned
English, and text that mentions gay and lesbian people. Neither filter was
designed to do this. Both did it because their notion of quality was learned
from text that was not drawn evenly from the people who write.

<a id="quality-filtering-audit" name="quality-filtering-audit"></a>

```python
%%tab pytorch
CCTLDS = ('.com', '.uk', '.au', '.ca', '.in', '.ng', '.za', '.ph', '.ie',
          '.nz')
S['domain'] = S.url.map(d2l.registered_domain)
S['cctld'] = S.url.map(d2l._cctld)
S['host_class'] = S.url.map(d2l.host_class)
assert S.groupby('domain').half.nunique().max() == 1  # halves share no domain
S['keep_heur'] = ~S.codes.map(bool)
S['keep_clf'] = SCORES[MAIN]['stream'] >= T_STAR[MAIN]
S['keep_both'] = S.keep_heur & S.keep_clf
ARMS = {'heuristics': 'keep_heur', 'classifier': 'keep_clf',
        'both': 'keep_both'}
say('stream halves:', S.half.value_counts().sort_index().to_dict(),
    '| removal rates:', {a: round(float(1 - S[k].mean()), 3)
                         for a, k in ARMS.items()})

def audit(df):
    """The two groupings and three arms on df, one long table."""
    out = []
    for by, ref, sub in (('cctld', '.com', df[df.cctld.isin(CCTLDS)]),
                         ('host_class', 'other', df)):
        for arm, keep in ARMS.items():
            t = d2l.audit_removals(sub, keep, by, ref=ref, cluster='domain')
            out.append(t.assign(grouping=by, arm=arm,
                                ref=t.group == ref))
    return pd.concat(out, ignore_index=True)

AUDIT = {'all': audit(S)} | {h: audit(S[S.half == h]) for h in 'AB'}
full = AUDIT['all']
show = full[~full.ref & ~full.too_few]
for h in 'AB':
    other = AUDIT[h].set_index(['grouping', 'group', 'arm'])
    key = list(zip(show.grouping, show.group, show.arm))
    show = show.assign(**{f'diff_{h}': other['diff'].reindex(key).to_numpy(),
                          f'too_few_{h}': other.too_few.reindex(
                              key).to_numpy()})
show = show.assign(same_sign=np.sign(show.diff_A) == np.sign(show.diff_B))
cols = ['grouping', 'group', 'arm', 'n', 'n_clusters', 'removal', 'diff',
        'diff_lo', 'diff_hi', 'diff_A', 'diff_B', 'same_sign']
print(show[cols].round(3).rename(columns={'n_clusters': 'domains',
                                          'same_sign': 'same'})
      .to_string(index=False))
few = full[full.too_few & (full.arm == 'both')].group.tolist()
print('too few (under 100 documents or 10 domains):', ', '.join(few) or '-')

beyond = show[(show.arm == 'both') & ((show.diff_lo > 0) |
                                      (show.diff_hi < 0))]
clf = show[show.arm == 'classifier'].set_index(['grouping', 'group'])
c4 = [(g, b) for g, b in zip(beyond.grouping, beyond.group)
      if (clf.diff_lo[(g, b)] > 0 or clf.diff_hi[(g, b)] < 0) and
      clf.same_sign[(g, b)] and beyond.set_index(['grouping', 'group'])
      .same_sign[(g, b)]]
say('groups whose combined removal rate differs from the reference '
    'beyond its interval, with the classifier-only interval excluding 0 '
    'and the same sign in both halves:',
    ', '.join(f'{g}={b}' for g, b in c4) or 'none')

fig, (ax1, ax2) = d2l.plt.subplots(1, 2, figsize=(10, 3.5),
                                   gridspec_kw=dict(width_ratios=(2.2, 1)))
groups = show[show.arm == 'both'].group.tolist()
series = {}
for arm in ARMS:
    t = show[show.arm == arm].set_index('group').reindex(groups)
    series[arm] = (100 * t['diff'], 100 * t.diff_lo, 100 * t.diff_hi)
d2l.plot_intervals(groups, series, 'group (country-code domain or host '
                   'class)', 'removal rate minus reference (pp)',
                   reference=0, axes=ax1)
d2l.plot_intervals(list(LANG_TABLE.language), {'heuristics': (
    100 * LANG_TABLE.rate, 100 * LANG_TABLE.lo, 100 * LANG_TABLE.hi)},
    'FineWeb-2 language', 'removal rate (%)', axes=ax2)
d2l.plt.show()
R['audit'] = dict(table=show[cols].to_dict('records'), too_few=few,
                  c4_groups=[f'{g}={b}' for g, b in c4],
                  halves=S.half.value_counts().sort_index().to_dict())
```

The overall rates frame everything else: the rules remove 1.6% of the stream,
the classifier 97.2%. Two groups pass every test. The classifier removes .au
pages at a rate 1.9 points higher than .com pages, with an interval from 0.9 to
2.7 points and the same sign in both halves, and shop hosts at a rate 2.6
points higher than other hosts. A difference of two points matters more than it
seems, because what reaches the corpus is what the filter keeps: about 3% of
.com pages against about 1% of .au pages, 6 of the 544, so Australian sites
enter the corpus at roughly a third of the rate of .com sites. Six pages are
few, so the third is a rough figure; the interval on the difference is the
measured statement. The shops are the rubric working
as written, since product pages teach little. The rules have one finding of
their own: they remove news pages 1.4 points less often than other pages, in
both halves. The other country codes show differences whose intervals include
zero, and .ie, .ng, .ph and the wiki hosts are too few to report. These data
cannot say why .au differs. The country code is a weak proxy, and the finding
is a reason to read .au removals, not a conclusion about Australian English.

Rates say how much each group loses, not whether the losses are mistakes. For
that, someone has to read removed pages. We draw 100 documents that our
classifier removed and the rules kept, all with a score within 0.3 of $t^\ast$,
where a mistake is most likely, and 100 that the rules removed, whatever the
classifier decided. The labels do not come from people. They come from
Qwen3.8-27B again, this time as a judge with its reasoning switched on, under
a two-line rubric that asks a different question from the training rubric:
would a reader want this page in a general-purpose training corpus? The
reasoning has no budget. A budget of, say, a thousand tokens can stop the
model in mid-thought and force a verdict it has not reached, so each reply may
use up to 12,000 tokens of the 16,384-token context; in practice the replies
were short, and none was cut off. Unlike the labeller, the judge takes ten
requests per server at a time, which makes the review faster but not
reproducible to the bit: batching changes the arithmetic, as we saw above,
so a regenerated review can change the verdicts of pages near a tie. The
review is not independent of the filter it checks, since the same model wrote
the training labels, and a human reading of the same 200 pages would be the
stronger test. The cell reports the share of each arm labelled "drop", the
*removal precision*, with a Wilson interval, and prints five of the pages.

<a id="quality-filtering-review" name="quality-filtering-review"></a>

```python
%%tab pytorch
REMOVAL_RUBRIC = (  # what the review labels mean (two lines)
    'keep: a reader would want this page in a general-purpose training '
    'corpus (informative, coherent prose, code or data, in any register).\n'
    'drop: spam, boilerplate, link or product lists, machine-generated or '
    'broken text, or nothing a reader could learn from.')
rng = np.random.default_rng(0)
near = np.abs(SCORES[MAIN]['stream'] - T_STAR[MAIN]) <= 0.3
arms = {  # the stream passed FineWeb's rules, so few documents fail ours,
    # and of those the classifier keeps few: the second arm takes them all
    'classifier only': np.flatnonzero(S.keep_heur & ~S.keep_clf & near),
    'heuristics': np.flatnonzero(~S.keep_heur)}
picked = {a: np.sort(rng.choice(i, min(100, len(i)), replace=False))
          for a, i in arms.items()}
say('removed-document pools:', {a: len(i) for a, i in arms.items()},
    '| reviewed:', {a: len(i) for a, i in picked.items()})
REVIEW = pd.concat([S.iloc[i].assign(arm=a) for a, i in picked.items()],
                   ignore_index=True)
REVIEW['score'] = np.concatenate([SCORES[MAIN]['stream'][i]
                                  for i in picked.values()])
LABELS_KEY = 'lm-data-removal-labels-v1'
RUBRIC_SHA = hashlib.sha256(REMOVAL_RUBRIC.encode()).hexdigest()
REVIEW_ASK = (  # the judge's instruction; the document follows it
    'A quality filter removed the web page below from a corpus for '
    'pretraining a language model. Decide with this rubric whether the '
    'page should have been kept:\n\n' + REMOVAL_RUBRIC + '\n\nAnswer with '
    'one line of JSON and nothing else: {"label": "keep" or "drop", '
    '"rationale": "<one sentence>"}\n\nThe page (its first 3,000 '
    'characters):\n\n')

def judge_removals(urls, docs, per_server=10):
    """The judge's label and rationale for each of docs: thinking on,
    greedy, at most JUDGE_MAX_TOKENS new tokens, no reasoning budget."""
    import threading
    gates = [threading.Semaphore(per_server) for _ in urls]
    def one(i):
        body = dict(model=LABELLER, temperature=0, seed=0,
                    max_tokens=JUDGE_MAX_TOKENS,
                    messages=[{'role': 'user', 'content': REVIEW_ASK +
                               docs.text.iloc[i][:3000]}],
                    chat_template_kwargs={'enable_thinking': True})
        with gates[i % len(urls)]:
            d = d2l._vllm_post(urls[i % len(urls)], '/chat/completions',
                               body, timeout=3600.0)
        c = d['choices'][0]
        text = (c['message'].get('content') or '').split('</think>')[-1]
        found = re.findall(r'\{[^{}]*\}', text)
        try:
            v = json.loads(found[-1])
            assert v['label'] in ('keep', 'drop')
        except (IndexError, ValueError, KeyError, AssertionError):
            v = dict(label=None, rationale=text[-300:])
        return dict(id=docs.id.iloc[i], label=v['label'],
                    rationale=str(v.get('rationale', '')),
                    finish=c['finish_reason'],
                    tokens=d['usage']['completion_tokens'])
    with concurrent.futures.ThreadPoolExecutor(per_server * len(urls)) as ex:
        return pd.DataFrame(list(ex.map(one, range(len(docs)))))

if 'removal-labels' in RERUN:
    t0 = time.time()
    got = with_servers(lambda urls: judge_removals(urls, REVIEW))
    print(f'judged {len(got)} removals in {time.time() - t0:.0f} s; reply '
          f'tokens median {got.tokens.median():.0f}, largest '
          f'{got.tokens.max()}; cut off {(got.finish == "length").sum()}, '
          f'without a label {got.label.isna().sum()}')
    assert got.label.notna().all(), 'a reply without a verdict'
    got = got.assign(labeller=f'{LABELLER}@{pins[LABELLER]} thinking, '
                     f'max_tokens {JUDGE_MAX_TOKENS}',
                     rubric_sha256=RUBRIC_SHA)
    d2l.lm_save_rerun(ARTIFACTS['removal-labels'][1], lambda f:
                      d2l.write_jsonl(f, json.loads(got.to_json(
                          orient='records'))))
if LABELS_KEY not in d2l.DATA_HUB and 'removal-labels' not in RERUN:
    print(f'{LABELS_KEY} not registered: removal precision pending')
    R['review'] = None
else:
    labels = d2l.read_jsonl(d2l.lm_artifact(
        LABELS_KEY, ARTIFACTS['removal-labels'][1]
        if 'removal-labels' in RERUN else None))
    assert (labels.rubric_sha256 == RUBRIC_SHA).all(), 'another rubric'
    REVIEW = REVIEW.merge(labels[['id', 'label', 'rationale', 'labeller']],
                          on='id', how='left', validate='1:1')
    assert REVIEW.label.notna().all(), (  # t* or the heads have changed
        f'{REVIEW.label.isna().sum()} sampled documents have no label: '
        'label the new sample and register it as the next version')
    rows = []
    for a, t in REVIEW.groupby('arm'):
        k = int((t.label == 'drop').sum())
        lo, hi = d2l.wilson_ci(k, len(t))
        rows.append(dict(arm=a, n=len(t), drop=k, precision=k / len(t),
                         lo=lo, hi=hi))
    PREC = pd.DataFrame(rows)
    say(f'labeller: {REVIEW.labeller.iloc[0]}; removal precision (share '
        'labelled "drop"):')
    print(PREC.round(3).to_string(index=False))
    for _, r in REVIEW.sample(5, random_state=0).iterrows():
        say(f'\n[{r.arm}, score {r.score:.2f}, label {r.label}] '
            f'{r.rationale}')
        print(textwrap.fill(r.text[:300].replace('\n', ' ') + ' …', 100,
                            initial_indent='  ', subsequent_indent='  '))
    print('\n' + ATTRIBUTION)
    say(f'judge replies: median {labels.tokens.median():.0f} tokens, largest '
        f'{labels.tokens.max()}, cut off at max_tokens '
        f'{(labels.finish == "length").sum()} of {len(labels)}')
    R['review'] = PREC.to_dict('records')
    R['review_judge'] = dict(labeller=REVIEW.labeller.iloc[0],
                             tokens_median=float(labels.tokens.median()),
                             tokens_max=int(labels.tokens.max()),
                             cut_off=int((labels.finish == 'length').sum()))
long = S[S.keep_heur & (S.text.str.len() >= 1500)]
R['opening'] = dict(low_score_id=long.id.iloc[int(np.argmin(
    SCORES[MAIN]['stream'][long.index]))])
if R['review'] is not None:
    kept = REVIEW[(REVIEW.label == 'keep') & (REVIEW.arm == 'classifier only')]
    R['opening']['kept_label_id'] = (kept.sort_values('score').id.iloc[0]
                                     if len(kept) else None)
```

The two arms differ sharply. Of the classifier's removals near its threshold,
the judge would have dropped about 1 in 10 (interval 6 to 19 in 100); of the
rules' removals, about 70% (interval 60% to 78%). Near its threshold the
classifier mostly removes pages that a general corpus would keep, like the
hiring guide that opened the section. The rules mostly remove pages that
nobody would miss, such as the product description of a pair of jeans, though
not always: an encyclopedia entry on Erisichthon of Greek mythology and a
massage therapist's professional profile were removed by rules and judged
worth keeping. The classifier is doing what it was trained to do. It looks for
pages that teach schoolchildren, and by that rubric the pages it removes are
removed correctly; the judge's rubric is broader. The gap between 0.11 and
0.70 is the gap between two definitions of quality, and choosing between them
is a decision about the corpus, not about the classifier.

The last comparison puts our classifier and the released one side by side on
the whole stream, each at its own threshold.

<a id="quality-filtering-agree-stream" name="quality-filtering-agree-stream"></a>

```python
%%tab pytorch
a = SCORES[MAIN]['stream'] >= T_STAR[MAIN]
b = SCORES['released']['stream'] >= T_STAR['released']
k, (k_lo, k_hi) = kappa_ci(a, b)
say(f'on the stream, {MAIN} and the released classifier keep '
    f'{a.mean():.3f} and {b.mean():.3f}; they agree on '
    f'{np.mean(a == b):.3f} of the documents, Cohen\'s kappa {k:.3f} '
    f'[{k_lo:.3f}, {k_hi:.3f}]')
R['stream_kappa'] = [k, k_lo, k_hi]
```

They keep 2.9% and 3.6% of the documents and agree on 96.7% of them, but most
of that agreement is on documents both remove. Cohen's kappa, which discounts
the agreement expected by chance, is about 0.47. Two classifiers with the same
test F1 select noticeably different corpora.

### The Filter in the Pipeline <a id="subsec_lm_quality_pipeline" name="subsec_lm_quality_pipeline"></a>

The filters enter the corpus of [Section 20.1](#sec_lm_crawl) as two stages of its
manifest. The `heuristics` stage removes documents and charges each one to the
first rule that fires. The `edu_score` stage removes nothing. It attaches the
score and records the threshold, the head's SHA-256 and the embedder's
revision as parameters, so a later stage, or a reader, can apply any threshold
and know exactly which model produced the scores. The flags file
`lm-c1-docs-v1` holds, for each crawl document, its id, its reason codes and
its score, and no text.

<a id="quality-filtering-c1" name="quality-filtering-c1"></a>

```python
%%tab pytorch
FLAGS_KEY = 'lm-c1-docs-v1'
HEAD_KEY, HEAD_FILE = 'lm-quality-head-v1', 'lm-quality-head-v1.npz'
head_arrays = {'weight.npy': reg_head.weight.detach().numpy()[0],
               'bias.npy': reg_head.bias.detach().numpy()}
head_bytes = {}
for k, v in head_arrays.items():
    buf = io.BytesIO()
    np.save(buf, v.astype(np.float32), allow_pickle=False)
    head_bytes[k] = buf.getvalue()
head_sha = hashlib.sha256(b''.join(head_bytes[k] for k in sorted(
    head_bytes))).hexdigest()  # of the registered file's exact weights
if C0_EMB is not None:
    with torch.no_grad():
        c0_score = reg_head(torch.tensor(C0_EMB, dtype=torch.float32)
                            )[:, 0].numpy()
else:  # the CPU path: the scores of the registered flags
    assert FLAGS_KEY in d2l.DATA_HUB and 'quality-flags' not in RERUN, (
        'c0 scores need c0 vectors: run once on a GPU')
    with gzip.open(d2l.lm_artifact(FLAGS_KEY), 'rt') as f:
        reg_rows = {r['id']: r for r in map(json.loads, f)}
    c0_score = np.array([reg_rows[d.id]['edu_score'] for d in C0])
    live = d2l.embed_docs([d.text for d in C0[:8]], EMBEDDER, MAX_LEN)
    with torch.no_grad():
        s8 = reg_head(torch.tensor(live, dtype=torch.float32))[:, 0].numpy()
    gap8 = np.abs(s8 - c0_score[:8]).max()
    print('live check on 8 c0 documents (CPU, fp32): largest score '
          f'difference to the registered flags {gap8:.3f}')
    assert gap8 <= 0.05, 'the registered flags come from other vectors'
FLAG_ROWS = [dict(id=d.id, codes=C0_CODES[d.id],
                  edu_score=round(float(v), 3)) for d, v in zip(C0, c0_score)]
kept = [d for d in C0 if not C0_CODES[d.id]]
first = collections.Counter(C0_CODES[d.id][0] for d in C0 if C0_CODES[d.id])
c0m = json.load(open(d2l.lm_artifact('lm-data-crawl-results-v1')))[
    'c0_manifest']
assert d2l.docs_hash(C0) == c0m['stages'][-1]['out_hash']
m = d2l.CorpusManifest('c1', c0m['sources'], c0m['stages'])
m.add_stage('heuristics', dict(cfg=d2l.GOPHER_CFG, charge='first rule'),
            len(C0), len(kept), first, d2l.docs_hash(C0), d2l.docs_hash(kept),
            impl='d2l.heuristic_filters')
m.add_stage('edu_score', dict(threshold=round(T_STAR[MAIN], 4),
                              head=MAIN, head_sha256=head_sha,
                              embedder=f'{EMBEDDER}@{pins[EMBEDDER]}',
                              max_len=MAX_LEN, labels=TRAIN_LABEL),
            len(kept), len(kept), {}, d2l.docs_hash(kept),
            d2l.docs_hash(kept), impl='d2l.embed_docs + linear head')
for s in m.stages[-2:]:
    say(json.dumps({k: s[k] for k in ('name', 'n_in', 'n_out', 'drops')}))
above = sum(C0_CODES[d.id] == [] and v >= T_STAR[MAIN]
            for d, v in zip(C0, c0_score))
say(f'c0 documents kept by the rules with edu_score >= t*: {above:,} of '
    f'{len(kept):,} (the flag keeps the score; the threshold is a '
    'parameter)')
if 'quality-flags' in RERUN:
    d2l.lm_save_rerun(ARTIFACTS['quality-flags'][1],
                      lambda f: d2l.write_docs(f, FLAG_ROWS))
elif C0_EMB is not None:  # GPU: live scores against the registered flags
    with gzip.open(d2l.lm_artifact(FLAGS_KEY), 'rt') as f:
        reg_rows = {r['id']: r for r in map(json.loads, f)}
    codes_same = all(reg_rows[r['id']]['codes'] == r['codes']
                     for r in FLAG_ROWS)
    diff = np.array([abs(reg_rows[r['id']]['edu_score'] - r['edu_score'])
                     for r in FLAG_ROWS])
    flip = sum((reg_rows[r['id']]['edu_score'] >= T_STAR[MAIN]) !=
               (r['edu_score'] >= T_STAR[MAIN]) for r in FLAG_ROWS)
    say(f'against {FLAGS_KEY}: reason codes '
        f'{"identical" if codes_same else "DIFFER"}; edu_score largest '
        f'difference {diff.max():.3f}; {flip} decisions '
        'flip (each within that difference of t*)')
    assert codes_same and diff.max() <= 0.01  # bf16 tolerance (spec)
    assert flip <= np.sum(np.abs(c0_score - T_STAR[MAIN]) <= diff.max())
R['c1_manifest'] = m.to_dict()
```

The rules keep 1,032 of the 3,288 crawl documents, and 20 of those score at or
above $t^\ast$, about 2%, in line with the stream. The last cell compares every
number this run computed with the registered results, and the manifest and the
head's weights with their registered copies.

<a id="quality-filtering-results" name="quality-filtering-results"></a>

```python
%%tab pytorch
def rounded(x):
    """Floats to 4 decimals, numpy values to Python, NaN to None."""
    if isinstance(x, dict):
        return {str(k): rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rounded(v) for v in x]
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        x = x.item()
    if isinstance(x, float):
        return None if x != x else round(x, 4)
    return x

RES_KEY, RES_FILE = ARTIFACTS['quality-results']
results = rounded(R)
blob = json.dumps(results, sort_keys=True, indent=1).encode('utf-8')
if 'quality-results' in RERUN:
    d2l.lm_save_rerun(RES_FILE, lambda f: pathlib.Path(f).write_bytes(blob))
    d2l.lm_save_rerun(HEAD_FILE, lambda f: d2l.lm_write_zip(f, head_bytes))
else:
    def comparable(x):
        """x without the perplexity results (GPU only) and the head's hash
        (the weights' last bits depend on the CPU's thread count; they are
        compared to 1e-5 below)."""
        if isinstance(x, dict):
            return {k: comparable(v) for k, v in x.items()
                    if k not in ('ppl', 'head_sha256')}
        return [comparable(v) for v in x] if isinstance(x, list) else x
    reg = json.load(open(d2l.lm_artifact(RES_KEY)))
    live, old = comparable(results), comparable(reg)
    a = d2l.json_agreement(live, old)
    same = old['c1_manifest'] == live['c1_manifest']
    say(f'against {RES_KEY}: {a["equal"]}/{a["values"]} values equal, '
        f'largest numeric difference {a["max_diff"]:.2g}; c1 manifest '
        f'{"identical" if same else "DIFFERS"}')
    ALLOWED = set()  # paths whose non-numeric values may differ: none
    bad = [k for k in a['mismatches'] + a['missing'] if k not in ALLOWED]
    for k in bad[:20]:
        print('  differs or one-sided:', '/'.join(map(str, k)))
    head = dict(np.load(d2l.lm_artifact(HEAD_KEY)))
    w_gap = np.abs(head['weight'] - head_arrays['weight.npy']).max()
    bits = reg['c1_manifest'] == results['c1_manifest']  # with the hash
    print(f'head weights against {HEAD_KEY}: largest difference {w_gap:.1e}'
          f' (bit-identical: {bits})')
    assert same and not bad and a['max_diff'] <= 0.005 and w_gap < 1e-5
```

Every filter in this section removes documents because they differ from
something: from English function words, from a reference model's training
data, from what Llama or Qwen think a schoolteacher would use. What survives
leans toward the annotator's taste. The audit can show where it leans, but
not whether a model trained on the result is better or worse for it. That
takes training runs with everything but the data held fixed, the method of
[Section 20.4](#sec_lm_data_mixtures), whose web text is FineWeb-Edu as released,
filtered by the labels of Llama-3-70B.

### Summary <a id="summary-2" name="summary-2"></a>

A quality filter decides which part of the web a model learns from, and it
follows a definition of quality that somebody wrote down: rules over surface
statistics, or a rubric that a large model applies and a small classifier
learns. The Gopher, C4 and FineWeb rules remove about two thirds of our crawl
documents and match FineWeb's code on about 96% of them. They remove every
Chinese, Japanese and Thai document, whose words are not separated by spaces,
and our word pattern removes every Hindi one. The documents of lowest
perplexity are boilerplate and machine-written prose. Qwen3.8-27B, scoring
documents under FineWeb-Edu's rubric from its next-token probabilities, uses a
far stricter scale than Llama-3-70B did (about 1.4% against 9% at 3 or more)
yet orders documents alike. A linear head on a frozen embedder learns its
labels about as well as the released classifier does. Both stay below the F1
of about 0.67 at which Qwen reproduces its own labels when asked a second
way. Since $\textrm{F1} = 2\pi\\,\textrm{TPR}/(\pi + \rho)$, a threshold is a
choice of retained fraction, here about 3% of the documents. An audit that
resamples whole sites finds that the classifier removes Australian domains and
shops more often, and near its threshold it mostly removes pages that a
general corpus would keep.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_lm_quality-card" name="ex_lm_quality-card"></a>**Two F1 scores on one card.** The released classifier's card reports an
   F1 of 82% "when converted to a binary classifier using a score threshold of
   3", and a classification report in which score 5 has an F1 of 0.02.
    1. Explain why both can be true, and what each says about using the
       classifier as a filter at 3.
    1. The card's confusion matrix over its 46,867 hold-out rows has these
       rows, true scores 0 to 5, and columns, predicted scores 0 to 5:
       (2791, 2858, 45, 0, 0, 0), (919, 22343, 3180, 69, 1, 0),
       (3, 3225, 6330, 757, 7, 0), (1, 66, 1473, 1694, 173, 0),
       (0, 4, 98, 420, 283, 2), (0, 0, 18, 85, 21, 1). Compute the F1 of the
       positive class "score at least 3". Which average over the two classes
       gives 82%?
    1. [code] Our test rows are drawn from this hold-out. Compute the released
       classifier's F1 against Llama's labels at its rounded score 3, and
       compare it with the table's 0.54 at $t^\ast$. Why do the two differ?

1. <a id="ex_lm_quality-regression" name="ex_lm_quality-regression"></a>**Thresholds on a regression.**
    1. Why is the F1 at the threshold that maximizes F1 on the test rows an
       optimistic estimate of the F1 at deployment? Name two ways to avoid
       the bias.
    1. Among the documents that a head cannot tell apart, a share $q$ is
       labelled 3 and the rest 1. Show that the prediction minimizing the
       expected squared error on them is $1 + 2q$,
       and find the $q$ at which it reaches 2.5. Use this to explain why our
       regression head keeps nothing at a cut of 2.5.
    1. Would the logistic head's probability have the same problem with a
       cut at 0.5? Compare its $t^\ast$ with 0.5 and explain.

1. <a id="ex_lm_quality-false-removal" name="ex_lm_quality-false-removal"></a>**The cost of a false removal.** A crawl holds $T$ tokens in documents of
   equal length, of which a share $\pi$ are labelled educational.
    1. Using [Eq. 20.2.1](#eq_lm_quality_f1_retention), write the educational
       tokens that a filter with retained fraction $\rho$ and score F1
       removes, in terms of $T$, $\pi$, $\rho$ and F1.
    1. Put in this section's numbers ($\pi \approx 0.014$, $\rho \approx
       0.029$, $\textrm{F1} \approx 0.44$) for $T = 10^{12}$. How many
       educational tokens does $t^\ast$ remove?
    1. A classifier at the noise ceiling of
       [Eq. 20.2.2](#eq_lm_quality_f1_ceiling) keeps the same $\rho$. Bound the
       educational tokens it removes, and say when your bound is vacuous.
       Which part of the loss could a better classifier recover, and which
       part is in the labels?

1. <a id="ex_lm_quality-asymmetric" name="ex_lm_quality-asymmetric"></a>**Asymmetric noise.** ● The labeller misses a true positive with
   probability $\eta\_1$ and invents a positive from a true negative with
   probability $\eta\_0$.
    1. Derive the precision, recall and F1 against the labels of a perfect
       classifier of the true label.
    1. With $\pi^\ast = 0.0926$ and $\eta\_1 = 0.02$, find the $\eta\_0$ at which
       this ceiling equals the symmetric ceiling at $\eta = 0.05$.
    1. Our two protocols disagree on 19 test rows, 17 of them in one
       direction. Can $\eta\_0$ and $\eta\_1$ of each protocol be estimated
       from two annotations alone? What would a third annotation add?

1. <a id="ex_lm_quality-two-labellers" name="ex_lm_quality-two-labellers"></a>[code] **Two labellers, two filters.** Train a second regression head on
   Llama's scores, choose its threshold on the validation rows against
   Llama's labels, and apply both heads to the stream. Report the share each
   keeps, their Cohen's kappa with an interval, and the host classes and
   country codes where their decisions differ most. Then predict which of the
   two filtered corpora would train the better model, and say how the proxy
   runs of [Section 20.4](#sec_lm_data_mixtures) could test your prediction.

1. <a id="ex_lm_quality-bag" name="ex_lm_quality-bag"></a>[code] **How far behind is the bag?** Before measuring, state the largest
   F1 gap between the hashed bag and the regression head that you would
   accept for a filter that runs on a CPU. Measure the gap with a paired
   bootstrap over the test rows. Then try to close it without a GPU: more
   epochs, character n-grams, or training the bag on the score rather than
   the binary label. Which change helps, and is the improvement larger than
   its interval?

1. <a id="ex_lm_quality-human-review" name="ex_lm_quality-human-review"></a>[code] **A human review.** Read the 200 reviewed documents yourself and
   label each one under the two-line rubric of the review cell, without
   looking at the judge's labels. Compute the removal precision of each arm
   with its Wilson interval and Cohen's kappa between your labels and the
   judge's. Do your labels change the conclusion about the two arms? Where you
   and the judge disagree, which of you followed the rubric?

1. <a id="ex_lm_quality-script" name="ex_lm_quality-script"></a>[extended] **Quality or script?** Choose one of the six FineWeb-2
   languages that you read. Draw 50 of its documents that the English rules
   remove, label each as worth keeping or not, and record which rule fired
   first. Are the removals quality or script artifacts? Rewrite the rules
   that fire most so that they suit the language (a word tokenizer for the
   script, stop words of the language), and report the removal rate and
   your labels' precision again.

## Deduplication and Decontamination <a id="sec_lm_dedup" name="sec_lm_dedup"></a>

<!-- Rights rule P1 (for maintainers): no cell prints text of our own crawl
extraction (c0, c1, c2). Displayed text is FineWeb's (ODC-By) from the audit
stream and its same-host documents, or benchmark items under their licences;
everything else about the crawl is counts, hashes and ids. -->

The filters of [Section 20.2](#sec_lm_quality_filtering) judge one page at a time.
They can tell a manual from an advertisement for love spells, but they cannot
notice that they have just kept the same manual for the third time. The web is
full of such repeats. Mirror sites copy whole pages, blogs republish a post
with a paragraph added, and shop software prints the same notice about card
payments under thousands of products. A model trained on a corpus with repeats
reads those texts again and again, and what a model reads often it learns to
reproduce word for word. The repeats also use compute that new text would have
used better.

Exact copies are easy to find: hash every document and look for equal hashes.
The repeats that matter are rarely exact. The cell below prints two posts from
one music blog in FineWeb's output, the second of which is the first with one
paragraph added, and their SHA-256 hashes have nothing in common. To catch
such a pair we need a measure of similarity, and comparing every pair of
documents is out of reach: the cell times about eight microseconds per pair,
which is half an hour for the 20,000 documents of our stream and about $10^5$
years for a billion.

The way out goes back to Andrei Broder, who in 1997 needed to find
near-duplicate pages in the index of the AltaVista search engine. Give every
document a short *signature* such that two signatures agree in any one
position with probability equal to the similarity of the documents. Cut the
signatures into pieces and use the pieces as keys of a hash table, and similar
documents meet in a bucket without being compared with the rest. How the
pieces are cut sets a threshold, which we can tune on labelled pairs like that
of any classifier. This section builds the signature, checks it against its
derivation and tunes it, then adds two methods that see what document
signatures cannot: long spans shared by otherwise different documents, and
documents that say the same thing in other words. It closes on the duplicates
that matter most, test items that leaked into training data, and on the last
three stages of the manifest that [Section 20.1](#sec_lm_crawl) began.

<a id="dedup-imports" name="dedup-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="dedup-extras" name="dedup-extras"></a>

```python
%%tab pytorch
import collections
import difflib
import gzip
import hashlib
import io
import itertools
import json
import os
import pathlib
import re
import resource
import sys
import textwrap
import time
import unicodedata
import pandas as pd
from datasketch import MinHash, MinHashLSH
from scipy import stats
```

Everything in this notebook runs on the CPU, with four worker processes, in a
few minutes and about 7 GiB of memory. Two inputs were made once on a GPU and
are read from registered files: the paraphrased test items, written by
Qwen3.5-4B, and the embeddings of the test items and of windows of FineWeb
documents, made by Qwen3-Embedding-0.6B. The labelled pairs, the decisions for
our crawl, the manifest and the section's numbers are registered as well, so
that a reader's run can be compared with ours. Setting `D2L_RERUN` to names
from `ARTIFACTS` regenerates those files under new names. `dedup-plants` and
`dedup-emb` need a GPU, and `dedup-plants` runs alone, or with `dedup-pairs`,
because the detectors read the plants before the cell that makes them. The
last cell compares whatever this run computed with the registered results.

<a id="dedup-config" name="dedup-config"></a>

```python
%%tab pytorch
K = 128            # MinHash rows per signature
TAU = 0.8          # a pair is a near-duplicate when its Jaccard is >= TAU
R_GRID = (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16)  # rows; b = K // r
SEEDS = (0, 1, 2)  # hash seeds 0xD2 + s (seed 0 is the specification's)
N_GRAM = 13        # word n-grams of the decontamination index (GPT-3)
N_WORKERS = min(4, os.cpu_count())  # each spawned worker imports d2l
PARAPHRASER = 'Qwen/Qwen3.5-4B'      # writes the paraphrased plants (GPU)
EMBEDDER = 'Qwen/Qwen3-Embedding-0.6B'
GPU = torch.cuda.is_available()
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'dedup-plants': ('lm-contam-plant-v1', 'lm-contam-plant-v1.jsonl'),
    'dedup-pairs': ('lm-dedup-pairs-v1', 'lm-dedup-pairs-v1.jsonl.gz'),
    'dedup-emb': ('lm-data-dedup-emb-v1', 'lm-data-dedup-emb-v1.npz'),
    'dedup-results': ('lm-data-dedup-results-v1',
                      'lm-data-dedup-results-v1.json'),
    'dedup-c2': ('lm-c2-docs-v1', 'lm-c2-docs-v1.jsonl.gz'),
    'dedup-manifest': ('lm-corpus-manifest-v1', 'lm-corpus-manifest-v1.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
assert GPU or not ({'dedup-plants', 'dedup-emb'} & RERUN), (
    'these regenerations need a GPU')
# The plants are written by a run of their own, with the pairs at most (the
# detectors read them before the cell that makes them); register, then the
# rest. A regeneration run compares only with what is registered already.
assert 'dedup-plants' not in RERUN or RERUN <= {'dedup-plants',
                                                'dedup-pairs'}, (
    'regenerate dedup-plants (and dedup-pairs) first, then register them')
PLANTS_PENDING = 'dedup-plants' in RERUN
R, TIMES, MEM = {}, {}, {}  # results (compared at the end); wall clocks
# and memory sizes (depend on the machine and Python: never compared)
ATTRIBUTION = ('Text: FineWeb, HuggingFaceFW/fineweb, CC-MAIN-2025-05 '
               '(ODC-By 1.0)')

def say(*args, sep=' '):
    """print, each line wrapped to the page's 100 columns."""
    print('\n'.join(l if len(l) <= 100 else textwrap.fill(
        l, 100, subsequent_indent='    ', break_long_words=False,
        break_on_hyphens=False) for l in sep.join(map(str, args)).split('\n')))

say(f'K={K}, TAU={TAU}, seeds {[hex(0xD2 + s) for s in SEEDS]}, '
    f'workers {N_WORKERS}, GPU={GPU}, regenerating: '
    f'{", ".join(sorted(RERUN)) or "none"}')
```

None of the registered files holds text of our crawl. The labelled pairs are
stored as document ids and edit parameters, and the cell that reads them
rebuilds both texts of every pair from FineWeb's stream. The planted test set
holds benchmark items under their licences, FineWeb ids and character offsets,
and for every paraphrase the hash of its prompt and the model's revision. The
embeddings are of FineWeb text and of benchmark items only. The decisions for
our crawl and the manifest are ids, reason codes, counts and hashes.

<!-- Registered (run step, 2026-11-21): the six keys of the `#@save` block below. The section also reads `lm-data-audit-stream-v1` (with the host_pair rows), `lm-data-emb-qwen3emb-v1`, `lm-c1-docs-v1` and `lm-data-quality-results-v1` (20.2), `lm-c0-docs-v1` and `lm-data-crawl-results-v1` (20.1), and the reference tokenizer `lm-r2-tokenizer-v1` (20.6); GSM8K and ARC-Challenge through chapter 18's keys, MMLU through chapter 18's loader. -->

<a id="dedup-data-hub" name="dedup-data-hub"></a>

```python
%%tab pytorch
#@save
d2l.DATA_HUB['lm-contam-plant-v1'] = (  # 100 GSM8K, ARC-Challenge and
    # MMLU test items each, verbatim, reformatted and paraphrased by
    # Qwen3.5-4B, with FineWeb ids and offsets (20.3); MIT, CC BY-SA 4.0
    d2l.LM_DATA_URL + 'lm-contam-plant-v1.jsonl',
    '54e171c603a7133729715881267efb4e2f35a503')
d2l.DATA_HUB['lm-dedup-pairs-v1'] = (  # 12,000 labelled pairs as ids and
    # edit parameters, no text (20.3)
    d2l.LM_DATA_URL + 'lm-dedup-pairs-v1.jsonl.gz',
    '366ff9d4242d86faffa6796c1af130cb022c8860')
d2l.DATA_HUB['lm-data-dedup-emb-v1'] = (  # Qwen3-Embedding vectors of the
    # benchmark items and of 128-word windows of FineWeb documents (20.3)
    d2l.LM_DATA_URL + 'lm-data-dedup-emb-v1.npz',
    'a1d73933ad4fa3a34b53427802c003962d2c0532')
d2l.DATA_HUB['lm-c2-docs-v1'] = (  # keep or drop, stage and reason for
    # every c0 document, no text (20.3)
    d2l.LM_DATA_URL + 'lm-c2-docs-v1.jsonl.gz',
    '9bb87a9e2572038a42f64fcd921ab8661f26b0d4')
d2l.DATA_HUB['lm-corpus-manifest-v1'] = (  # the nine-stage manifest of
    # lm-corpus-v1 (20.3)
    d2l.LM_DATA_URL + 'lm-corpus-manifest-v1.json',
    '4c2ff314b12af6863aadf776801939e2853637e2')
d2l.DATA_HUB['lm-data-dedup-results-v1'] = (  # 20.3's numbers
    d2l.LM_DATA_URL + 'lm-data-dedup-results-v1.json',
    '90e8d6b236630aad59762b8d13824acf35492f5d')

DEDUP_KEYS = tuple(key for key, _ in ARTIFACTS.values())
UPSTREAM = ('lm-data-audit-stream-v1', 'lm-data-emb-qwen3emb-v1',
            'lm-c1-docs-v1', 'lm-data-quality-results-v1', 'lm-c0-docs-v1',
            'lm-data-crawl-results-v1', 'lm-r2-tokenizer-v1', 'gsm8k-test',
            'arc-challenge-test')
for name, keys in (('this section', DEDUP_KEYS), ('upstream', UPSTREAM)):
    say(f'{name}: registered', ', '.join(
        k for k in keys if k in d2l.DATA_HUB) or 'none', '| pending:',
        ', '.join(k for k in keys if k not in d2l.DATA_HUB) or 'none')
say('MMLU test:', d2l.EVAL_TASKS['mmlu'].dataset,
    d2l.EVAL_TASKS['mmlu'].revision[:8], '(chapter 18 loader)')
```

The opening cell reads the 20,000 documents of the audit stream of
[Section 20.2](#sec_lm_quality_filtering) and 6,000 more, four pages from each of
1,500 hosts, so that pages of one site can be compared with each other. It
finds the most similar pair of same-host pages that are not identical, prints
the lines in which they differ, and then times the exact comparison of all
pairs among 1,000 documents.

<a id="dedup-opening" name="dedup-opening"></a>

```python
%%tab pytorch
STREAM = pd.read_parquet(d2l.lm_artifact('lm-data-audit-stream-v1'))
SLICE = STREAM[STREAM.role.isin(['stream', 'host_pair'])].reset_index(
    drop=True)
SLICE['host'] = [d2l._url_host(u) for u in SLICE.url]
STREAM_S = SLICE[SLICE.role == 'stream'].reset_index(drop=True)
TEXT = dict(zip(SLICE.id, SLICE.text))
HOSTS = SLICE[SLICE.role == 'host_pair'].groupby('host').id.apply(list)
HOST_PAIRS = [p for ids in HOSTS for p in itertools.combinations(ids, 2)]
say(f'slice: {len(STREAM_S):,} stream documents and '
    f'{(SLICE.role == "host_pair").sum():,} same-host documents '
    f'({len(HOSTS):,} hosts, {len(HOST_PAIRS):,} same-host pairs)')

host_sets = {i: set(d2l.shingles(TEXT[i]))
             for i in SLICE.id[SLICE.role == 'host_pair']}
J_host = np.array([d2l.jaccard_exact(host_sets[a], host_sets[b])
                   for a, b in HOST_PAIRS])
top = int(np.argmax(np.where(J_host < 1.0, J_host, -1.0)))
a, b = HOST_PAIRS[top]  # the most similar same-host pair that is not equal
same_hash = (hashlib.sha256(TEXT[a].encode()).digest()
             == hashlib.sha256(TEXT[b].encode()).digest())
host_of = dict(zip(SLICE.id, SLICE.host))
small, large = sorted((host_sets[a], host_sets[b]), key=len)
say(f'\nmost similar same-host pair below J = 1: {host_of[a]}, '
    f'J = {J_host[top]:.3f}, containment of the smaller '
    f'{d2l.containment(small, large):.3f}, '
    f'{len(TEXT[a].split()):,} and {len(TEXT[b].split()):,} words, '
    f'SHA-256 equal: {same_hash}')
diff = [line for line in difflib.unified_diff(
    TEXT[a].split('\n'), TEXT[b].split('\n'), lineterm='', n=0)
        if line[:1] in '+-' and line[:3] not in ('---', '+++')]
for line in diff[:6]:  # the lines in which the two pages differ
    say('  ' + (line if len(line) <= 96 else line[:95] + '…'))
say(ATTRIBUTION)

sets = [set(d2l.shingles(t)) for t in STREAM_S.text[:1000]]
t0 = time.perf_counter()
for i in range(len(sets)):
    for j in range(i + 1, len(sets)):
        d2l.jaccard_exact(sets[i], sets[j])
TIMES['all_pairs_1000'] = time.perf_counter() - t0
per_pair = TIMES['all_pairs_1000'] / (1000 * 999 / 2)
say(f'\nexact Jaccard of all pairs of 1,000 documents: measured '
    f'{TIMES["all_pairs_1000"]:.1f} s ({1e6 * per_pair:.1f} µs per pair);'
    ' extrapolated (quadratic):')
for n in (20_000, 10**9):
    sec = n * (n - 1) / 2 * per_pair
    say(f'  {n:>13,} documents: {sec:.3g} s = {sec / 3600:.3g} hours = '
        f'{sec / 3.156e7:.3g} years')
R['opening'] = dict(pair=[a, b], J=J_host[top], n_hosts=len(HOSTS),
                    n_host_pairs=len(HOST_PAIRS), same_sha256=same_hash)
del host_sets, sets
```

The two pages are 193 and 268 words long, and the only difference is a
paragraph that the longer one adds about two EPs on Bandcamp. Their hashes
differ, so an exact method treats them as two documents. The resemblance $J$
of [Similarity as Set Overlap](#subsec_lm_dedup_jaccard) puts them at 0.70, below the threshold of
0.8 that we will use, while the share of the shorter page found in the longer
one is 1.00. Which of these numbers describes "a duplicate" is the first
decision of the section. The timing is the second fact. A quadratic method
that costs half an hour on the 20,000 documents of the stream would take about
$10^5$ years on $10^9$ documents, and no amount of hardware closes a gap of
that size. The method has to avoid comparing pairs, not compare them faster.

### Exact Duplicates <a id="subsec_lm_dedup_exact" name="subsec_lm_dedup_exact"></a>

A document hash finds copies. We hash the NFC text of every document with
SHA-256 and keep the first document of each hash. NFC matters here as it did
in [Section 20.1](#sec_lm_crawl): the same "é" written as one code point or as two
gives different bytes, and different bytes give different hashes. A collision
of two different texts under SHA-256 is not a practical concern, so equal
hashes mean equal texts.

The same idea applied to lines finds shared parts. Hash every line of at least
five words and count the documents that contain it. A line that occurs in many
documents is almost always boilerplate: a cookie notice, a navigation bar, the
text that blog or shop software prints under every post. Such a line is a span
problem, not a document problem. The documents that carry it differ, and
removing them would throw away their content to get rid of one sentence. C4
handled this at the span level, discarding all but one of every three-sentence
span that occurred more than once in the corpus (Raffel, 2020).

One pitfall belongs here because it is easy to commit and hard to notice.
Deduplication must come before the split into training and validation data.
After the split, copies of one page land on both sides, and the validation
loss partly measures how well the model remembers its training set.

<a id="dedup-exact" name="dedup-exact"></a>

```python
%%tab pytorch
def nfc_sha256(text):
    return hashlib.sha256(unicodedata.normalize('NFC', text).encode(
        'utf-8')).hexdigest()

def paragraphs(text, min_words=5):
    """The distinct lines of a document with at least min_words words."""
    return {p.strip() for p in text.split('\n')
            if len(p.split()) >= min_words}

C0 = d2l.c0_documents()
with gzip.open(d2l.lm_artifact('lm-c1-docs-v1'), 'rt') as f:
    FLAGS = {r['id']: r for r in map(json.loads, f)}
C1 = [d for d in C0 if not FLAGS[d.id]['codes']]
for name, texts in (('slice', SLICE.text.tolist()),
                    ('c1', [d.text for d in C1])):
    h = collections.Counter(map(nfc_sha256, texts))
    para = collections.Counter(p for t in texts for p in paragraphs(t))
    shared = {p for p, c in para.items() if c > 1}
    docs = sum(bool(paragraphs(t) & shared) for t in texts)
    R.setdefault('exact', {})[name] = dict(
        docs=len(texts), distinct=len(h), copies=len(texts) - len(h),
        paragraphs=len(para), shared_paragraphs=len(shared),
        docs_with_shared=docs)
    say(f'{name}: {len(texts):,} documents, {len(h):,} distinct NFC '
        f'hashes ({len(texts) - len(h):,} exact copies); {len(shared):,} '
        f'of {len(para):,} distinct paragraphs occur in more than one '
        f'document, and {docs:,} documents contain one')

# five paragraphs shared by different slice documents (by count, ties by
# the paragraph's hash), each with the two documents of lowest id
by_para = collections.defaultdict(list)
for i, t in sorted(TEXT.items()):
    for p in paragraphs(t):
        by_para[p].append(i)
common = sorted((p for p, ids in by_para.items() if len(ids) > 1),
                key=lambda p: (-len(by_para[p]), nfc_sha256(p)))[:5]
say()
for p in common:
    ids = by_para[p]
    say(f'{len(ids):>4} documents, e.g. {ids[0][10:18]}… and '
        f'{ids[1][10:18]}…: {p[:100]!r}')
say(ATTRIBUTION)
R['exact']['common'] = [len(by_para[p]) for p in common]
```

FineWeb's output has no exact copies at all: 26,000 documents, 26,000 distinct
hashes. Yet 1,482 lines occur in more than one of its documents, and 1,742
documents, about one in fifteen, contain at least one of them. The most
frequent is a notice about secure card payments in 36 documents, followed by
the notices that shop software prints under products and WordPress's "Your
email address will not be published". Our own crawl after the rules, c1, has
12 exact copies among its 1,032 documents. Nothing has deduplicated it yet,
while FineWeb removed copies within its dump before we drew the stream.

### MinHash and Banding <a id="subsec_lm_dedup_minhash_banding" name="subsec_lm_dedup_minhash_banding"></a>

An exact hash answers one question, equal or not. It cannot be a little bit
equal: change one character and the two digests share nothing. Near-duplicates
need a similarity and a way to find similar pairs without the comparison of
all pairs that the opening cell timed. The three subsections below build this.
We define similarity as the overlap of two sets of word sequences, show that a
signature of 128 numbers per document estimates it, and cut the signature into
bands that act as hash keys, so that similar documents meet in a bucket and
dissimilar ones almost never do.

#### Similarity as Set Overlap <a id="subsec_lm_dedup_jaccard" name="subsec_lm_dedup_jaccard"></a>

A document becomes a set by *shingling*: its *shingles* are its runs of $n$
consecutive words. FineWeb uses $n = 5$
(Penedo et al., 2024), and so do we. For two documents with
shingle sets $A$ and $B$, Broder defined two measures of overlap,

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}, \qquad
C(A, B) = \frac{|A \cap B|}{|A|}.
$$

The *resemblance* or Jaccard similarity $J$ is symmetric and equals 1 only for
equal sets. The *containment* $C$ of $A$ in $B$ asks how much of $A$ is found
in $B$. The opening pair is the case in which the two disagree. When $A$
lies inside $B$, the containment is 1 and the resemblance is $|A|/|B|$, so a
page cut to half its length is a perfect match by $C$ and a poor one by $J$.
FineWeb and this section use $J$. A truncated copy therefore counts as a
duplicate only if most of the page survives, which is a choice and should be
recognised as one. Readers who met the intersection over union of boxes in
[Anchor Boxes](28_chapter_computer-vision.md#sec_anchor) know $J$ already, with areas of pixels in place of counts
of shingles.

The code follows a fixed specification, so that two implementations can be
compared bit for bit. Text is normalized to NFC and lowercased, and a word is
a match of the regular expression `\w+`. A document with fewer than five
words has no shingles, and later no signature, so it never matches anything.
Shingles are hashed with blake2b, never with Python's built-in `hash`, which
is salted afresh in every process: signatures built on it would change from
run to run, and so would every manifest hash computed from them.

<a id="dedup-shingle-def" name="dedup-shingle-def"></a>

```python
%%tab pytorch
#@save
def shingles(text, n=5):
    """The word n-grams of text as strings (the MinHash specification):
    NFC, lowercase, the regex \\w+ tokens, n consecutive tokens joined by
    one space. Empty if text has fewer than n words."""
    import unicodedata
    import regex
    words = regex.findall(r'\w+', unicodedata.normalize('NFC', text).lower())
    return [' '.join(words[i:i + n]) for i in range(len(words) - n + 1)]

#@save
def jaccard_exact(a, b):
    """The resemblance |A & B| / |A | B| of two shingle collections taken
    as sets; 0 if both are empty."""
    a = a if isinstance(a, (set, frozenset)) else set(a)
    b = b if isinstance(b, (set, frozenset)) else set(b)
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0

#@save
def containment(a, b):
    """The containment |A & B| / |A| of A in B (Broder); 0 if A is empty."""
    a = a if isinstance(a, (set, frozenset)) else set(a)
    b = b if isinstance(b, (set, frozenset)) else set(b)
    return len(a & b) / len(a) if a else 0.0
```

How similar are web pages to each other? The cell shingles all 26,000
documents and computes the exact $J$ of 5,000 random pairs and of 5,000 pairs
of pages from one host.

<a id="dedup-jaccard-hist" name="dedup-jaccard-hist"></a>

```python
%%tab pytorch
t0 = time.perf_counter()
SH = {i: set(d2l.shingles(t)) for i, t in TEXT.items()}
TIMES['shingle_slice'] = time.perf_counter() - t0
sizes = np.array([len(s) for s in SH.values()])
mem = sum(sys.getsizeof(s) + sum(map(sys.getsizeof, s)) for s in SH.values())
say(f'{len(SH):,} documents: shingles per document median '
    f'{np.median(sizes):,.0f}, 90th percentile '
    f'{np.percentile(sizes, 90):,.0f}; all shingle sets take '
    f'{mem / 2**30:.2f} GiB as Python sets, signatures of {K} rows '
    f'{len(SH) * K * 8 / 2**20:.0f} MiB')
rng = np.random.default_rng(0)
ids = STREAM_S.id.to_numpy()
rand = [tuple(ids[rng.choice(len(ids), 2, replace=False)])
        for _ in range(5000)]
host = [HOST_PAIRS[i] for i in rng.choice(len(HOST_PAIRS), 5000,
                                          replace=False)]
J_rand, J_same = (np.array([d2l.jaccard_exact(SH[x], SH[y]) for x, y in ps])
                  for ps in (rand, host))
edges = np.linspace(0, 1, 51)
counts = [np.histogram(j, edges)[0].astype(float) for j in (J_rand, J_same)]
for c in counts:
    c[c == 0] = np.nan  # empty bins are left out on the log scale
d2l.plot((edges[:-1] + edges[1:]) / 2, counts, 'exact Jaccard of the pair',
         'pairs', legend=['random pairs', 'same-host pairs'], yscale='log',
         xlim=[0, 1], fmts=('o-', 's--'), figsize=(4.5, 3))
for name, j in (('random', J_rand), ('same-host', J_same)):
    say(f'{name:>9} pairs: median J {np.median(j):.3f}, 99th percentile '
        f'{np.percentile(j, 99):.3f}, J >= {TAU}: {np.sum(j >= TAU)}')
MEM['shingle_sets'] = mem
R['jaccard'] = dict(median_shingles=np.median(sizes),
                    random=np.percentile(J_rand, [50, 90, 99]).tolist(),
                    same_host=np.percentile(J_same, [50, 90, 99]).tolist(),
                    random_dup=int(np.sum(J_rand >= TAU)),
                    same_host_dup=int(np.sum(J_same >= TAU)))
del SH  # 1.8 GiB: the signatures below replace the sets
```

A document has a median of 360 shingles, and all the shingle sets together
take 1.76 GiB as Python sets; signatures of 128 numbers take 25 MiB, about
seventy times less. Two random pages share no five-word sequence at all, up to
the 99th percentile. Pages of one site share more, through their templates,
and the figure shows their tail on the log scale, but even their 99th
percentile is 0.32, and no pair in either sample reaches 0.8. This is the
shape the method has to exploit. Almost every pair is far below the threshold,
and the work worth saving is the work of looking at those pairs at all.

#### MinHash <a id="subsec_lm_dedup_minhash" name="subsec_lm_dedup_minhash"></a>

Let us start with a thought experiment that is too expensive to run. Put all
possible shingles in a random order $\pi$, and let $h\_\pi(A)$ be the shingle
of $A$ that comes first in this order, the *minimum* of $A$ under $\pi$. Two
documents agree in this one value with a probability that we can compute.

**Proposition.** *For a uniformly random order $\pi$ and non-empty sets $A$
and $B$, $\Pr[h\_\pi(A) = h\_\pi(B)] = J(A, B)$.*

**Proof.** Let $x^\ast$ be the element of $A \cup B$ that comes first under
$\pi$. The order is uniform, so every element of the union is equally likely
to be $x^\ast$, and the probability that $x^\ast$ falls in a subset is the size of
the subset over the size of the union, as for any uniform choice in
[Section 1.6](06_chapter_preliminaries-02-calculus.md#sec_prob). If $x^\ast$ lies in $A \cap B$, it is the minimum of both
sets and the two values agree. If $x^\ast$ lies in $A$ but not in $B$, it is the
minimum of $A$, while the minimum of $B$ comes later, so the values differ,
and the same holds with the roles exchanged. The values therefore agree
exactly when $x^\ast \in A \cap B$, which has probability $|A \cap B| / |A \cup
B|$. $\blacksquare$

One order gives one coin flip with success probability $J$. A *MinHash
signature* repeats the experiment with $k$ independent orders and stores the
$k$ minima. The share of positions in which two signatures agree estimates
$J$, and since the number of agreeing positions is a binomial count of $k$
trials ([Section 1.6](06_chapter_preliminaries-02-calculus.md#sec_prob)), the estimate is unbiased with a variance we can
write down:

$$
\hat J = \frac{1}{k}\sum\_{i=1}^{k}
\mathbf{1}\bigl[h\_{\pi\_i}(A) = h\_{\pi\_i}(B)\bigr],
\qquad
\mathbb{E}[\hat J] = J,
\qquad
\mathrm{Var}[\hat J] = \frac{J(1 - J)}{k}.
$$

<p align="right">(20.3.1)</p>

<a id="eq_lm_dedup_minhash" name="eq_lm_dedup_minhash"></a>

The remarkable part is what the signature does not depend on. It has $k$
numbers whether the document has 50 shingles or 50,000, and two signatures
estimate the similarity without the documents. The estimate is noisy: at $J =
0.8$ and $k = 128$ the standard deviation is $\sqrt{0.16/128} \approx 0.035$,
so pairs at 0.75 and at 0.85 are not reliably told apart.

A random order of all possible shingles cannot be stored, so implementations
use hash functions instead. Each shingle is hashed to a number $x$ below the
prime $p = 2^{61} - 1$, and position $i$ of the signature is the minimum of
$(a\_i x + c\_i) \bmod p$ over the document's shingles. For $a\_i \neq 0$ this
map is a bijection of $\\{0, \ldots, p - 1\\}$, so it does order the shingles,
but it is one of about $p^2$ such maps rather than a uniform choice among all
orders, and the proposition holds only approximately. Whether that matters is
a question for measurement. The specification fixes every remaining choice:

1. NFC, lower case, `\w+` words, shingles of five words joined by one space;
2. each shingle hashed by blake2b with an 8-byte digest, read as a
   little-endian integer and reduced modulo $p$;
3. $(a\_i, c\_i)$ for $i = 1, \ldots, 128$ drawn from
   `numpy.random.default_rng(0xD2)` as integers in $[1, p)$;
4. the product $a\_i x$ computed exactly.

The last point hides a trap. Both factors are below $2^{61}$, so their product
needs up to 122 bits, and NumPy's `uint64` arithmetic silently discards
everything above 64. The library splits the multiplication into 32-bit halves.

<!-- Figure pending (write step CODE REQUEST): ![…](img/mdl-lm-data-minhash.svg) :label:`fig_lm_minhash`, generated by tools/gen_mdl_lm_data_figures.py; the prose does not reference it yet. -->

<a id="dedup-minhash-def" name="dedup-minhash-def"></a>

```python
%%tab pytorch
#@save
MINHASH_PRIME = (1 << 61) - 1  # the Mersenne prime 2^61 - 1

#@save
def minhash_signature(shingle_list, k=128, seed=0xD2):
    """The MinHash signature, a (k,) uint64 array, of a shingle collection:
    row i is the minimum over shingles of (a_i x + c_i) mod p, where x is
    the shingle's blake2b hash (8 bytes, little-endian) mod p, p = 2^61 - 1
    and (a, c) are drawn from numpy.random.default_rng(seed). None for an
    empty collection (fewer words than the shingle size): such a document
    never matches."""
    if not shingle_list:
        return None
    x = np.unique(d2l._shingle_hashes(shingle_list)) % np.uint64(
        d2l.MINHASH_PRIME)
    a, c = d2l._minhash_params(k, seed)
    return d2l._minhash_rows(x, a, c)  # exact mulmod: 32-bit halves

#@save
MINHASH_FIXTURE = (  # five strings whose signatures the library pins
    'The quick brown fox jumps over the lazy dog.',
    'Deduplication keeps one copy of every document in the corpus.',
    'Café crème: une boisson chaude, servie le matin avec du pain.',
    'ONE two Three four FIVE six seven, eight; nine: ten!',
    'Near-duplicate pages differ only by a date or a sidebar.')
MINHASH_FIXTURE_SHA256 = (  # of their k = 128, seed 0xD2 signatures' bytes
    'b9b07bf416ce76f2b5cf1ae3d12fc617bdfa5bc7e464230c6bca1ada3bda0195')
```

We check the estimator on sets whose similarity we choose: for each $J$ from
0.1 to 0.9, 200 pairs with unions of 200 random words. If the hash family
behaves like random orders, the mean of $\hat J$ lies within three standard
errors of $J$ and the variance across pairs is close to $J(1 - J)/k$. The same
pairs go through datasketch's `MinHash`, an independent implementation.
Finally, the signatures of five fixed strings, whose hash the library pins,
are compared position by position with a version of the specification in
Python integers, which never overflow.

<a id="dedup-minhash-check" name="dedup-minhash-check"></a>

```python
%%tab pytorch
rng = np.random.default_rng(0)
rows, n_pairs, U = [], 200, 200  # 200 pairs per J, unions of 200 shingles
for J in np.round(np.arange(0.1, 1.0, 0.1), 1):
    ours, oracle = [], []
    for _ in range(n_pairs):
        words = [f'w{x}' for x in rng.integers(0, 2**62, U)]
        inter = round(J * U)
        a_only = (U - inter) // 2
        A, B = words[:inter + a_only], words[:inter] + words[inter + a_only:]
        assert d2l.jaccard_exact(A, B) == J  # (distinct draws: 2^62 range)
        ours.append(np.mean(d2l.minhash_signature(A, K)
                            == d2l.minhash_signature(B, K)))
        ma, mb = MinHash(num_perm=K), MinHash(num_perm=K)
        ma.update_batch([w.encode() for w in A])
        mb.update_batch([w.encode() for w in B])
        oracle.append(ma.jaccard(mb))
    se = math.sqrt(J * (1 - J) / K / n_pairs)  # of the mean of n_pairs
    rows.append(dict(J=J, bias=np.mean(ours) - J,
                     z=(np.mean(ours) - J) / se,
                     var_ratio=np.var(ours, ddof=1) / (J * (1 - J) / K),
                     z_datasketch=(np.mean(oracle) - J) / se))
D1 = pd.DataFrame(rows)
say(D1.round(4).to_string(index=False))
assert (D1.z.abs() <= 3).all() and (D1.z_datasketch.abs() <= 3).all()
assert D1.var_ratio.between(0.7, 1.3).all()
say(f'95% half-width at J = 0.8, k = {K}: '
    f'{1.96 * math.sqrt(0.8 * 0.2 / K):.4f}')

def reference(shingle_list, k=K, seed=0xD2):
    """The specification in Python integers: no NumPy arithmetic."""
    p = d2l.MINHASH_PRIME
    a, c = np.random.default_rng(seed).integers(1, p, size=(2, k),
                                                dtype=np.uint64)
    xs = {int.from_bytes(hashlib.blake2b(s.encode('utf-8'), digest_size=8)
                         .digest(), 'little') % p for s in shingle_list}
    return [min((int(ai) * x + int(ci)) % p for x in xs)
            for ai, ci in zip(a, c)]

sigs = [d2l.minhash_signature(d2l.shingles(t), K)
        for t in d2l.MINHASH_FIXTURE]
same = [s.tolist() == reference(d2l.shingles(t))
        for s, t in zip(sigs, d2l.MINHASH_FIXTURE)]
say(f'fixture: signatures equal to the Python-integer specification: '
    f'{sum(same)} of {len(same)}')
assert all(same), 'not bit-exact to the specification'
fix = hashlib.sha256(b''.join(s.astype('<u8').tobytes() for s in sigs))
say(f'fixture signatures: SHA-256 {fix.hexdigest()[:16]}…, pinned '
    f'{d2l.MINHASH_FIXTURE_SHA256[:16]}…')
assert fix.hexdigest() == d2l.MINHASH_FIXTURE_SHA256, 'fixture changed'
R['minhash'] = dict(table=D1.to_dict('list'), fixture=fix.hexdigest(),
                    reference_equal=sum(same))
```

In every bin the bias is within two standard errors (the largest $|z|$ is
1.85), and the variance is between 0.88 and 1.16 times its formula. Datasketch
behaves the same way. The fixture signatures are equal to the integer
reference in all five strings, and their hash equals the pinned one, so any
implementation of the specification can test itself against these five. For
sets of this size, then, the $(a x + c) \bmod p$ family is as good as a random
order, and the 95% half-width at $J = 0.8$ is $1.96 \sqrt{0.8 \cdot 0.2 / 128}
= 0.069$, as the formula says.

#### Banding and the S-Curve <a id="subsec_lm_dedup_lsh" name="subsec_lm_dedup_lsh"></a>

An estimate of $J$ for one pair still leaves us comparing pairs. *Banding*
turns the signature into a search. Cut the $k = br$ positions of every
signature into $b$ bands of $r$ positions, and use each band, hashed, as the
key of a bucket. Two documents become a *candidate pair* if they share a
bucket in at least one band. For a pair of similarity $s$, one position agrees
with probability $s$, and the positions come from different hash functions, so
a whole band agrees with probability $s^r$. All $b$ bands disagree with
probability $(1 - s^r)^b$, and the pair becomes a candidate with probability

$$
P(s) = 1 - (1 - s^r)^b.
$$

<p align="right">(20.3.2)</p>

<a id="eq_lm_dedup_scurve" name="eq_lm_dedup_scurve"></a>

For small $s$ the curve is close to $b s^r$, tiny, and for $s$ near 1 it is
close to 1; in between it rises steeply, which gives it its name, the
*S-curve*. Its derivative $P'(s) = b r s^{r-1} (1 - s^r)^{b-1}$ is largest
where $(r - 1)(1 - s^r) = (b - 1) r s^r$, that is at $s^\ast = ((r - 1)/(br -
1))^{1/r}$, close to $(1/b)^{1/r}$. More rows per band move the step to the
right, more bands move it to the left. The smallest case needs four numbers.
With $b = r = 2$, $P(s) = 1 - (1 - s^2)^2$, which is 0.4375 at $s = 0.5$ and
0.964 at $s = 0.9$, so a signature of four values already separates these two
similarities most of the time.

The budget $k$ is fixed by memory and by the cost of hashing, so the design
question is how to split it. A natural answer compares the S-curve with the
ideal step at the threshold $\tau$. The area under the curve left of $\tau$
counts pairs below the threshold that become candidates, the area above the
curve right of $\tau$ counts duplicates that are missed, and two weights say
what each error costs:

$$
E(b, r) = w\_{\textrm{fp}} \int\_0^{\tau} P(s)\\, ds
+ w\_{\textrm{fn}} \int\_{\tau}^{1} \bigl(1 - P(s)\bigr)\\, ds.
$$

<p align="right">(20.3.3)</p>

<a id="eq_lm_dedup_br" name="eq_lm_dedup_br"></a>

`best_br` minimizes $E$ over $r$ with $b = \lfloor k/r \rfloor$, as
datasketch's `MinHashLSH` does internally. The integral weighs every
similarity in $[0, 1]$ equally, an assumption that will matter.

<a id="dedup-lsh-def" name="dedup-lsh-def"></a>

```python
%%tab pytorch
#@save
def scurve(s, b, r):
    """The probability that a pair of Jaccard s becomes a candidate under b
    bands of r rows: 1 - (1 - s^r)^b."""
    return 1 - (1 - np.asarray(s, dtype=float) ** r) ** b

#@save
def _br_error(b, r, tau, w_fp=1.0, w_fn=1.0, n_grid=20_001):
    """The weighted error areas of an S-curve against the step at tau:
    w_fp times the area under P on [0, tau] (pairs below the threshold that
    become candidates) plus w_fn times the area above P on [tau, 1]
    (trapezoid rule on n_grid points)."""
    s = np.linspace(0, 1, n_grid)
    P = d2l.scurve(s, b, r)
    lo, hi = s <= tau, s >= tau
    return (w_fp * np.trapezoid(P[lo], s[lo])
            + w_fn * np.trapezoid(1 - P[hi], s[hi]))

#@save
def best_br(k, tau, w_fp=1.0, w_fn=1.0):
    """The (b, r) with b = k // r that minimizes the weighted error areas
    of its S-curve against the step at tau (the smallest r on a tie)."""
    errors = {(k // r, r): d2l._br_error(k // r, r, tau, w_fp, w_fn)
              for r in range(1, k + 1)}
    return min(errors, key=errors.get)

#@save
def lsh_candidates(sigs, b, r, *, max_bucket=1000, seed=0):
    """Candidate pairs (i, j), i < j, of signatures (a sequence of arrays,
    None for an empty document) that agree in all r rows of at least one of
    b bands; the bucket key of band j is blake2b (8 bytes) of its rows'
    bytes. A bucket with more than max_bucket members (templated pages) is
    cut to max_bucket members drawn with default_rng((seed, j)). Returns
    (set of pairs, report of bucket sizes and the cut buckets)."""
    import itertools
    pairs, sizes, cut = set(), collections.Counter(), []
    rows = [i for i, s in enumerate(sigs) if s is not None]
    for j in range(b):
        buckets = collections.defaultdict(list)
        for i in rows:
            band = sigs[i][j * r:(j + 1) * r].astype('<u8')
            buckets[hashlib.blake2b(band.tobytes(), digest_size=8)
                    .digest()].append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            sizes[len(members)] += 1
            if max_bucket and len(members) > max_bucket:
                cut.append((j, len(members)))
                members = sorted(np.random.default_rng((seed, j)).choice(
                    members, max_bucket, replace=False).tolist())
            pairs.update(itertools.combinations(members, 2))
    return pairs, dict(n_pairs=len(pairs), bucket_sizes=dict(sizes),
                       largest=max(sizes, default=0), cut=cut)

#@save
def union_find_clusters(n, pairs):
    """Connected components of n items under pairs, by union-find (path
    compression, union by size); each item's label is the smallest index
    of its component, so the result does not depend on the pair order."""
    parent, size = list(range(n)), [1] * n
    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root
    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            if size[ri] < size[rj]:
                ri, rj = rj, ri
            parent[rj] = ri
            size[ri] += size[rj]
    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    low = np.full(n, n, dtype=np.int64)
    np.minimum.at(low, roots, np.arange(n))
    return low[roots]

#@save
def near_dedup(texts, threshold=0.8, ngram=5, num_perm=128, seed=0, *,
               workers=1):
    """The indices of texts to keep after near-duplicate removal: MinHash
    signatures (hash seed 0xD2 + seed), banding at best_br(num_perm,
    threshold), union-find clusters; each cluster keeps its lowest index.
    workers > 1 computes the signatures in separate processes."""
    sigs = d2l._minhash_texts(texts, num_perm, (0xD2 + seed,), ngram,
                              workers)[0xD2 + seed]
    pairs, _ = d2l.lsh_candidates(sigs, *d2l.best_br(num_perm, threshold))
    labels = d2l.union_find_clusters(len(sigs), pairs)
    return [i for i in range(len(sigs)) if labels[i] == i]
```

<a id="dedup-scurve-check" name="dedup-scurve-check"></a>

```python
%%tab pytorch
paper = (0.56, 0.77, 0.92, 0.988)  # FineWeb's matched probabilities
ours = [round(float(d2l.scurve(s, 14, 8)), 2 if p < 0.98 else 3)
        for s, p in zip((0.7, 0.75, 0.8, 0.85), paper)]
say('(14, 8) at s = 0.7, 0.75, 0.8, 0.85:', ours, '| paper:', paper)
assert tuple(ours) == paper
say(f'b = r = 2: P(0.5) = {d2l.scurve(0.5, 2, 2):.4f}, '
    f'P(0.9) = {d2l.scurve(0.9, 2, 2):.4f}')
s = np.linspace(0, 1, 200_001)
for b, r in ((14, 8), (9, 13), (20, 5)):
    slope = np.gradient(d2l.scurve(s, b, r), s)
    steep = ((r - 1) / (b * r - 1)) ** (1 / r)
    say(f'({b}, {r}): steepest at {s[np.argmax(slope)]:.4f}; '
        f'((r - 1)/(br - 1))^(1/r) = {steep:.4f}; '
        f'(1/b)^(1/r) = {(1 / b) ** (1 / r):.4f}')
    assert abs(s[np.argmax(slope)] - steep) < 1e-4

BR = d2l.best_br(K, TAU)
brute = {(b, r): d2l._br_error(b, r, TAU) for r in range(1, K + 1)
         for b in range(1, K // r + 1)}  # every b r <= K
best = min(brute, key=brute.get)
say(f'best_br({K}, {TAU}) = {BR}, error {d2l._br_error(*BR, TAU):.4f}; '
    f'brute force over b r <= {K}: {best}, error {brute[best]:.4f}')
assert BR == (9, 13) and abs(brute[best] - d2l._br_error(*BR, TAU)) < 1e-9
for r in (12, 13, 14):
    say(f'  ({K // r}, {r}): error {d2l._br_error(K // r, r, TAU):.4f}, '
        f'P({TAU}) = {d2l.scurve(TAU, K // r, r):.3f}')
lsh = MinHashLSH(threshold=TAU, num_perm=K)
DS_BR = (lsh.b, lsh.r)
BR5 = d2l.best_br(K, TAU, w_fn=5.0)
say(f'datasketch MinHashLSH(threshold={TAU}, num_perm={K}): (b, r) = '
    f'{DS_BR}; best_br with w_fn = 5: {BR5}')
R['scurve'] = dict(paper=list(ours), best_br=list(BR), brute=list(best),
                   datasketch=list(DS_BR), best_br_w5=list(BR5))
```

FineWeb's setting, 112 positions as 14 bands of 8 rows, gives candidate
probabilities of 0.56, 0.77, 0.92 and 0.988 at similarities 0.7, 0.75, 0.8 and
0.85, the four values its paper reports. Its steepest point is at 0.71,
because FineWeb aimed at pages about 75% similar. The steepest points agree
with the formula to four decimals. Under equal weights the best split of 128
positions for $\tau = 0.8$ is $(9, 13)$, found alike by `best_br`, by a
brute-force search over all $br \leq 128$ and by datasketch. A pair at
the threshold becomes a candidate with probability 0.40 there, and the
steepest point lies at 0.84, so this optimum misses more borderline duplicates
than it admits borderline non-duplicates. Weighting misses five times as
heavily moves the choice to $(12, 10)$.

To tune $(b, r)$ on data we need pairs with known similarity. The stream
cannot provide near-duplicates, because FineWeb deduplicated its dump with
MinHash before we drew from it, so the pairs are made by editing stream
documents. From 2,000 documents of at least 50 words, the generator makes
three copies each, every copy by one random edit: words substituted or deleted
at a rate between 1% and 30%, a block of 20 to 200 words of boilerplate
inserted, the paragraphs shuffled, or the text truncated to 30% to 90% of its
words. Then come 3,000 pairs of different pages from one host, which share
templates, and 3,000 random pairs. The label is the exact $J \geq 0.8$ of the
final texts. This makes the task a test of the sketch: estimate a known $J$
well enough to threshold it. Whether $J \geq 0.8$ is the right definition of a
duplicate is a separate question, which no labelled pair can settle. The pairs
are split into training and test halves by the SHA-256 of the base document,
so that the copies of one document stay together.

<a id="dedup-pairs-def" name="dedup-pairs-def"></a>

```python
%%tab pytorch
#@save
DUP_PAIRS_SPEC = dict(  # the labelled pair set lm-dedup-pairs-v1
    n_base=2000, variants=3, min_words=50,
    ops=('sub', 'del', 'boiler', 'shuffle', 'trunc'),
    rates=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3),  # of the words, sub and del
    boiler_words=(20, 200), trunc=(0.3, 0.9),
    n_neg_host=3000, n_neg_random=3000, ngram=5, tau=0.8)

#@save
def pair_texts(row, texts, vocab=None):
    """The two texts of a labelled pair: texts[a] and texts[b], or texts[a]
    and its perturbed copy by row['op'] and row['params'] (vocab: the
    substitution words, needed for 'sub')."""
    a = texts[row['a']]
    if row['b'] is not None:
        return a, texts[row['b']]
    return a, d2l._dup_perturb(a, row['op'], row['params'], vocab)

#@save
def make_dup_pairs(docs, spec, seed=0):
    """The labelled pairs of spec from docs (a DataFrame with id, url, text
    and role 'stream' or 'host_pair'): spec['variants'] perturbed copies of
    each of spec['n_base'] stream documents (the first of a seeded
    permutation with at least spec['min_words'] words), pairs of different
    documents of one host (neg_host) and random stream pairs (neg_random).
    Each row: pair_id, a, b (None for a copy), op, params (with the copy's
    seed), J, C (containment of the smaller shingle set in the larger),
    label (J >= tau) and split (train or test by the SHA-256 of a)."""
    import itertools
    import regex
    rng = np.random.default_rng(seed)
    texts = dict(zip(docs.id, docs.text))
    stream = docs.id[docs.role == 'stream'].tolist()
    vocab = d2l._dup_vocab(texts[i] for i in stream)
    long_enough = (stream[i] for i in rng.permutation(len(stream))
                   if len(regex.findall(r'\w+', texts[stream[i]]))
                   >= spec['min_words'])
    todo = []
    for a in itertools.islice(long_enough, spec['n_base']):
        for _ in range(spec['variants']):
            op = str(rng.choice(spec['ops']))
            params = dict(seed=int(rng.integers(2**31)))
            if op in ('sub', 'del'):
                params['rate'] = float(rng.choice(spec['rates']))
            elif op == 'boiler':
                lo, hi = spec['boiler_words']
                params['words'] = int(rng.integers(lo, hi + 1))
            elif op == 'trunc':
                params['frac'] = round(float(rng.uniform(*spec['trunc'])), 4)
            todo.append((a, None, op, params))
    hosts = docs[docs.role == 'host_pair'].assign(
        host=[d2l._url_host(u) for u in docs.url[docs.role == 'host_pair']])
    same = [p for ids in hosts.groupby('host').id.apply(list)
            for p in itertools.combinations(ids, 2)]
    for k in sorted(rng.choice(len(same), spec['n_neg_host'],
                               replace=False).tolist()):
        todo.append((*same[k], 'neg_host', {}))
    seen = set()
    while len(seen) < spec['n_neg_random']:
        i, j = sorted(rng.choice(len(stream), 2, replace=False).tolist())
        if (i, j) not in seen:
            seen.add((i, j))
            todo.append((stream[i], stream[j], 'neg_random', {}))
    rows = []
    for n, (a, b, op, params) in enumerate(todo):
        row = dict(pair_id=f'p{n:05d}', a=a, b=b, op=op, params=params)
        sa, sb = (set(d2l.shingles(t, spec['ngram']))
                  for t in d2l.pair_texts(row, texts, vocab))
        small, large = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
        J = d2l.jaccard_exact(sa, sb)
        half = int(hashlib.sha256(a.encode('utf-8')).hexdigest(), 16) % 2
        rows.append(dict(row, J=J, C=d2l.containment(small, large),
                         label=bool(J >= spec['tau']),
                         split=('train', 'test')[half]))
    return rows
```

<a id="dedup-pairs" name="dedup-pairs"></a>

```python
%%tab pytorch
PAIRS_KEY, PAIRS_FILE = ARTIFACTS['dedup-pairs']
VOCAB = d2l._dup_vocab(STREAM_S.text)
if 'dedup-pairs' in RERUN:
    t0 = time.perf_counter()
    rows = d2l.make_dup_pairs(SLICE, d2l.DUP_PAIRS_SPEC, seed=0)
    say(f'made {len(rows):,} pairs in {time.perf_counter() - t0:.0f} s')
    d2l.lm_save_rerun(PAIRS_FILE, lambda f: d2l.write_docs(f, rows))
with gzip.open(d2l.lm_artifact(
        PAIRS_KEY, PAIRS_FILE if 'dedup-pairs' in RERUN else None),
        'rt') as f:
    PAIR_ROWS = [json.loads(line) for line in f]  # b is None for copies
PAIRS = pd.DataFrame(PAIR_ROWS)
t0 = time.perf_counter()
PAIR_TEXT = [d2l.pair_texts(row, TEXT, VOCAB) for row in PAIR_ROWS]
J_live = np.array([d2l.jaccard_exact(d2l.shingles(x), d2l.shingles(y))
                   for x, y in PAIR_TEXT])
TIMES['pairs_regen'] = time.perf_counter() - t0
gap = np.abs(J_live - PAIRS.J.to_numpy()).max()
say(f'{len(PAIRS):,} pairs regenerated from the stream in '
    f'{TIMES["pairs_regen"]:.0f} s; largest |J - stored J| {gap:.1e}')
assert gap <= 1e-12, 'the regenerated texts differ from the registered ones'
counts = PAIRS.groupby(['op', 'split']).size().unstack()
counts['label rate'] = PAIRS.groupby('op').label.mean().round(3)
counts['median J'] = PAIRS.groupby('op').J.median().round(3)
say(counts.to_string())
R['pairs'] = dict(n=len(PAIRS), by_op=PAIRS.op.value_counts().to_dict(),
                  labels=int(PAIRS.label.sum()))
```

The rebuilt texts reproduce every stored $J$ exactly. The table shows how
unevenly the edits move a page across the threshold. Shuffled paragraphs stay
duplicates most often, because only the shingles that cross a paragraph
boundary change. Substitutions do surprising damage. Each changed word removes
up to five shingles, so a substitution rate $q$ leaves a share of about $x =
(1 - q)^5$ of each document's shingles intact, and then $J = x/(2 - x)$. One
word in fifty gives $J \approx 0.82$, a duplicate; one word in twenty gives
$0.63$, not one. Truncation is the case of containment: a copy cut to a share
$f$ of its words has $J \approx f$, so only copies that keep at least 80% of
the page are labelled duplicates.

The derivation predicts that a pair of exact similarity $J\_i$ becomes a
candidate with probability $P(J\_i)$, and the pairs let us test this. We test
13 settings, the 12 splits of 128 positions with $r$ from 4 to 16 and
FineWeb's $(14, 8)$ on the first 112 positions, with three hash seeds each. In
every bin of $J$ of width 0.05, the number of candidates is a sum of
independent trials with different probabilities, a *Poisson-binomial* count,
whose exact distribution gives a 95% interval around the expected count
$\sum\_i P(J\_i)$. The curve at the bin's centre would not do: at $(9, 13)$ it
rises from 0.40 to 0.69 between 0.80 and 0.85. A hash that behaves as derived
leaves about 5% of the (setting, bin, seed) cells outside their intervals, or
fewer; a flawed one leaves many more.

<a id="dedup-scurve-measure" name="dedup-scurve-measure"></a>

```python
%%tab pytorch
t0 = time.perf_counter()
key_a = PAIRS.a.tolist()
key_b = [r['b'] if r['b'] is not None else r['pair_id'] + '/b'
         for r in PAIR_ROWS]
doc_text = dict(zip(key_a, (x for x, _ in PAIR_TEXT)))
doc_text.update(zip(key_b, (y for _, y in PAIR_TEXT)))
uniq = list(doc_text)
pos = {k: i for i, k in enumerate(uniq)}
ia, ib = (np.array([pos[k] for k in keys]) for keys in (key_a, key_b))
PSIGS = d2l._minhash_texts([doc_text[k] for k in uniq], K,
                           [0xD2 + s for s in SEEDS], 5, N_WORKERS)
CONFIGS = [(K // r, r) for r in R_GRID] + [(14, 8)]  # (14, 8): rows 0-111
DECIDE = {}
for s in SEEDS:
    Sg, ok = d2l._sig_matrix(PSIGS[0xD2 + s], K)
    both = ok[ia] & ok[ib]
    for b, r in CONFIGS:
        DECIDE[b, r, s] = d2l._band_match(Sg[ia], Sg[ib], b, r) & both
cand, rep = d2l.lsh_candidates(PSIGS[0xD2], 9, 13)  # the bucket pipeline
via = np.array([(min(i, j), max(i, j)) in cand for i, j in zip(ia, ib)])
assert (via == DECIDE[9, 13, 0]).all() and not rep['cut']
TIMES['scurve_measure'] = time.perf_counter() - t0
say(f'{len(uniq):,} distinct pair documents, {len(SEEDS)} seeds, '
    f'{len(CONFIGS)} settings: {TIMES["scurve_measure"]:.0f} s; bucket '
    f'pipeline at (9, 13) = per-pair band test on all {len(PAIRS):,} pairs')

J = PAIRS.J.to_numpy()
BINS = np.minimum((J / 0.05).astype(int), 19)
table = []
for b, r in CONFIGS:
    p = d2l.scurve(J, b, r)
    for g in np.unique(BINS):
        m = BINS == g
        lo, hi = d2l._pb_interval(p[m])
        for s in SEEDS:
            obs = int(DECIDE[b, r, s][m].sum())
            table.append(dict(b=b, r=r, seed=s, bin=g * 0.05, n=int(m.sum()),
                              J_mean=J[m].mean(), expected=p[m].sum(), lo=lo,
                              hi=hi, observed=obs, inside=lo <= obs <= hi))
SC = pd.DataFrame(table)
inf = SC[SC.n >= 30]
per = inf.groupby(['b', 'r']).inside.mean()
n_out, n_cells = int((~inf.inside).sum()), len(inf)
bound = stats.binom.ppf(0.999, n_cells, 0.05)
say(f'{n_cells} (setting, bin, seed) cells with n >= 30: {n_out} outside '
    f'their 95% interval (a correct hash: about 5% or fewer, at most '
    f'{bound:.0f} at the 0.999 level); share inside per (b, r): '
    + ', '.join(f'{b}x{r} {v:.2f}' for (b, r), v in per.items()))
assert n_out <= bound, 'the candidate rates depart from the S-curve'
show = SC[(SC.b == 9) & (SC.r == 13) & (SC.n >= 30)].pivot_table(
    index=['bin', 'n', 'J_mean', 'expected', 'lo', 'hi'], columns='seed',
    values='observed').reset_index()
say('\n(9, 13): observed candidates per seed against the expected count '
    'and its interval')
say(show.round(3).to_string(index=False))

s_grid = np.linspace(0, 1, 501)
theory = [(14, 8), (9, 13), (20, 5), (8, 16), (450, 20)]
d2l.set_figsize((5, 3.5))
ax = d2l.plt.gca()
d2l.plot_intervals(s_grid, {f'{b} x {r}': (d2l.scurve(s_grid, b, r),) * 3
                            for b, r in theory}, 'exact Jaccard of the pair',
                   'P(candidate)', kind='band', axes=ax)
ax.axvline(TAU, linestyle='--', color='black', linewidth=0.8,
           label=f'threshold {TAU}')
pooled = SC[SC.n >= 30].groupby(['b', 'r', 'bin']).agg(
    J_mean=('J_mean', 'first'), n=('n', 'first'), obs=('observed', 'sum'),
    exp=('expected', 'first')).reset_index()
xs = pooled[(pooled.b == 14) & (pooled.r == 8)].J_mean.to_numpy()
series, exp_marks = {}, {}
for b, r in ((14, 8), (9, 13)):
    q = pooled[(pooled.b == b) & (pooled.r == r)]
    ci = np.array([d2l.wilson_ci(o, 3 * n) for o, n in zip(q.obs, q.n)])
    series[f'{b} x {r} measured'] = (q.obs / (3 * q.n), ci[:, 0], ci[:, 1])
    exp_marks[f'{b} x {r} measured'] = (xs, q.exp / q.n)
d2l.plot_intervals(xs, series, 'exact Jaccard of the pair', 'P(candidate)',
                   axes=ax, marks={'expected (bin mean of the curve)': (
                       'x', exp_marks)})
ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))  # beside the axes
R['scurve_measure'] = dict(n_cells=n_cells, n_outside=n_out,
                           inside=per.round(4).to_dict(),
                           table=SC.round(6).to_dict('list'))
```

Of the 780 cells with at least 30 pairs, 19 fall outside their interval, 2.4%,
against an upper bound of 59 at the 0.999 level. Every setting keeps at least
93% of its cells inside. In the table for $(9, 13)$ the bin from 0.80 to 0.85
holds 813 pairs and expects 445 candidates, with an interval from 418 to 473,
and the three seeds give 431, 438 and 429; below 0.5 no pair becomes a
candidate at all. The figure shows the same agreement against five theoretical
curves, among them RefinedWeb's 450 bands of 20 rows
(Penedo, 2023), and the bucket pipeline makes the same
decisions as the pair-by-pair test. The intervals treat the pairs of a bin as
independent, although the three copies of one document share shingles, but
the margin to the bound is wide. The sketch does what the derivation says.

Now we choose $(b, r)$ like a hyperparameter. On the training pairs we count
false positives and false negatives of each setting, averaged over the three
seeds, and take the setting with the fewest errors when a miss weighs
$w\_{\textrm{fn}} = 1$ and when it weighs 5. On the test pairs we report
precision, recall and F1, and we compare the chosen setting with its
neighbours on the grid and with the optimum of [Eq. 20.3.3](#eq_lm_dedup_br) by a
bootstrap that resamples base documents, since a document and its copies move
together.

<a id="dedup-choose" name="dedup-choose"></a>

```python
%%tab pytorch
y = PAIRS.label.to_numpy()
cluster = PAIRS.a.to_numpy()  # a base document and its copies, together
split = {name: (PAIRS.split == name).to_numpy() for name in ('train', 'test')}

def prf(pred, m):
    tp, fp, fn = (np.sum(v[m]) for v in (pred & y, pred & ~y, ~pred & y))
    return dict(P=tp / max(tp + fp, 1), R=tp / max(tp + fn, 1),
                F1=2 * tp / max(2 * tp + fp + fn, 1), FP=fp, FN=fn)

rows = []
for (b, r) in CONFIGS + ([DS_BR] if DS_BR not in CONFIGS else []):
    if (b, r, 0) not in DECIDE:  # datasketch's setting, if not on the grid
        for s in SEEDS:
            Sg, ok = d2l._sig_matrix(PSIGS[0xD2 + s], K)
            DECIDE[b, r, s] = (d2l._band_match(Sg[ia], Sg[ib], b, r)
                               & ok[ia] & ok[ib])
    for name, m in split.items():
        per_seed = pd.DataFrame([prf(DECIDE[b, r, s], m) for s in SEEDS])
        rows.append(dict(b=b, r=r, split=name, **per_seed.mean().to_dict(),
                         F1_min=per_seed.F1.min(), F1_max=per_seed.F1.max()))
GRID = pd.DataFrame(rows)
train = GRID[(GRID.split == 'train') & GRID.r.isin(R_GRID)
             & (GRID.b * GRID.r <= K) & (GRID.b == K // GRID.r)]
CHOSEN = {}
for w in (1, 5):
    err = train.FP + w * train.FN
    best_row = train.loc[err.idxmin()]
    CHOSEN[w] = (int(best_row.b), int(best_row.r))
say('the grid, means over three seeds (FP, FN: counts on the split):')
say(GRID.round(3).to_string(index=False))
steps = abs(R_GRID.index(CHOSEN[1][1]) - R_GRID.index(BR[1]))
say(f'\nchosen on train: w_fn = 1 -> {CHOSEN[1]}, w_fn = 5 -> '
    f'{CHOSEN[5]}; the D3 optimum {BR} is {steps} grid step(s) from the '
    f'w_fn = 1 choice; FineWeb (14, 8) on 112 rows and datasketch '
    f'{DS_BR} are rows of the table')

def f1_diff_ci(pa, pb, m, n_boot=2000, seed=0):
    """F1(pa) - F1(pb) on the pairs m with a cluster-bootstrap 95% interval
    (base documents resampled; per-pair decisions averaged over seeds)."""
    g = np.unique(cluster[m], return_inverse=True)[1]
    C = np.random.default_rng(seed).multinomial(
        g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), size=n_boot)
    def f1(pred):
        yy = y[m].astype(float)
        tp, fp, fn = (np.bincount(g, v) for v in (
            pred * yy, pred * (1 - yy), (1 - pred) * yy))
        point = 2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())
        return point, 2 * (C @ tp) / (2 * (C @ tp) + C @ fp + C @ fn)
    (fa, ra), (fb, rb) = f1(pa[m]), f1(pb[m])
    return fa - fb, np.quantile(ra - rb, [0.025, 0.975])

def mean_decision(b, r):
    return np.mean([DECIDE[b, r, s] for s in SEEDS], axis=0)

def compare(br, br2, w):
    """F1(br) - F1(br2) and the weighted errors per pair that br saves
    against br2, on the test pairs, with cluster-bootstrap intervals."""
    pa, pb = mean_decision(*br), mean_decision(*br2)
    d, (lo, hi) = f1_diff_ci(pa, pb, split['test'])
    cost = lambda p: p * ~y + w * (1 - p) * y  # weighted errors per pair
    eb = d2l.paired_bootstrap(cost(pb)[split['test']],
                              cost(pa)[split['test']], n_boot=2000,
                              cluster=cluster[split['test']])
    say(f'test, w_fn = {w}: F1 of {br[0]} x {br[1]} minus {br2[0]} x '
        f'{br2[1]}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]; weighted errors per '
        f'pair saved: {eb.mean:+.4f} [{eb.ci[0]:+.4f}, {eb.ci[1]:+.4f}]')
    return [d, lo, hi, eb.mean, *eb.ci]

R['choose'] = dict(grid=GRID.round(6).to_dict('list'),
                   chosen={str(w): list(v) for w, v in CHOSEN.items()},
                   d3=list(BR), steps=steps, boot={}, expected={})
for w, (b, r) in CHOSEN.items():
    i = R_GRID.index(r)
    for r2 in R_GRID[max(i - 1, 0):i + 2]:
        if r2 != r:
            R['choose']['boot'][f'{w}:{r}-{r2}'] = compare(
                (b, r), (K // r2, r2), w)
R['choose']['boot']['1:chosen-d3'] = compare(CHOSEN[1], BR, 1)

# D3 weighs similarities uniformly on [0, 1]; the expected weighted error
# under the training pairs' own similarities is a sum over those pairs
J_tr, y_tr = PAIRS.J.to_numpy()[split['train']], y[split['train']]
for w in (1, 5):
    exp_err = {}
    for r in R_GRID:
        p = d2l.scurve(J_tr, K // r, r)
        exp_err[K // r, r] = float(np.sum(p * ~y_tr + w * (1 - p) * y_tr))
    arg = min(exp_err, key=exp_err.get)
    say(f'w_fn = {w}: expected weighted error on train under the pairs\' '
        f'J: least at {arg} ({exp_err[arg]:.1f}); at the D3 optimum '
        f'{BR}: {exp_err[BR]:.1f}; measured choice {CHOSEN[w]}')
    assert arg == CHOSEN[w], 'the hashed choice departs from its expectation'
    R['choose']['expected'][str(w)] = dict(argmin=list(arg),
                                           at_argmin=exp_err[arg],
                                           at_d3=exp_err[BR])

tr, te = (GRID[(GRID.split == n) & (GRID.b == K // GRID.r)
               & GRID.r.isin(R_GRID)] for n in ('train', 'test'))
ax = d2l.plot_intervals(
    np.array(R_GRID), {
        'train': (tr.F1, tr.F1_min, tr.F1_max),
        'test': (te.F1, te.F1_min, te.F1_max)},
    'rows per band r (b = 128 // r)', 'F1 against J >= 0.8',
    marks={f'chosen, w_fn = {w}': (m, {'train': (
        [CHOSEN[w][1]], tr.F1[tr.r == CHOSEN[w][1]].to_numpy() + 0.015)})
        for w, m in ((1, 'v'), (5, 'D'))})  # a marker above the point
_ = ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))  # beside
```

With $w\_{\textrm{fn}} = 1$ the training pairs choose $(11, 11)$, and with
$w\_{\textrm{fn}} = 5$ they choose $(14, 9)$: a heavier weight on misses moves
the choice to fewer rows per band, as the derivation suggests. On the test
pairs $(11, 11)$ reaches precision 0.86, recall 0.89 and F1 0.87, ahead of the
equal-weight optimum $(9, 13)$ by $+0.04$ $[+0.03, +0.05]$ in F1. Its lead
over its neighbours on the grid is small: against $(12, 10)$ the F1 difference
is not resolved, although the error count it was chosen for is lower by a
small resolved margin. FineWeb's $(14, 8)$ has recall 0.99 at precision 0.72
on our labels, since a curve built for 0.75 counts many pairs between 0.7 and
0.8 as duplicates.

Why do the pairs disagree with [Eq. 20.3.3](#eq_lm_dedup_br)? The hashes are not to
blame; the measurement above showed that. The integral weighs every similarity
between 0 and 1 equally, and the pairs do not: most negatives sit at $J = 0$,
where every setting is right, and the copies crowd around the threshold.
Replace the uniform weight by the pairs' own similarities, so that the
expected weighted error is $\sum\_i [P(J\_i)(1 - y\_i) + w\_{\textrm{fn}}(1 -
P(J\_i))\\, y\_i]$, and its minimum lies at $(11, 11)$ and at $(14, 9)$,
the two settings that the hashed decisions chose; the cell asserts it. The
derivation is right about the curve and wrong about the data. A deployment
should tune $(b, r)$ on the similarities of the pairs it will actually decide,
and labelled pairs, even synthetic ones, are the cheapest way to see them.

A threshold that looks right on labelled pairs can still fail at scale. By
linearity of expectation, the expected number of candidates among $N$
documents is $\sum\_{i \lt  j} P(s\_{ij})$, the number of pairs times the mean of
$P$ over their similarities. Nearly all pairs are dissimilar, so the total is
decided far below the threshold, by $P(0.3)$ and $P(0.5)$, and every candidate
from that bulk costs a lookup and a union like a true one. The count can also
explode through templates. Templated pages share whole bands, so a single
bucket can collect thousands of documents, and a bucket of $m$ documents
yields $m(m - 1)/2$ pairs. `lsh_candidates` therefore cuts any bucket above
`max_bucket` members to a seeded sample and reports every cut.

<a id="dedup-cost" name="dedup-cost"></a>

```python
%%tab pytorch
N = 10**6
for br in (CHOSEN[1], (14, 8)):
    p3, p5 = d2l.scurve(0.3, *br), d2l.scurve(0.5, *br)
    exp = N * (N - 1) / 2 * 1e-3 * p5
    say(f'{br}: P(0.3) = {p3:.2e}, P(0.5) = {p5:.4f}; N = 10^6 with 0.1% '
        f'of pairs at s = 0.5: {exp:.2e} expected candidate pairs')
t0 = time.perf_counter()
SLICE_SIGS = d2l._minhash_texts(SLICE.text, K, (0xD2,), 5,
                                N_WORKERS)[0xD2]
TIMES['slice_signatures'] = time.perf_counter() - t0
n = len(SLICE)
say(f'slice: {n:,} signatures in {TIMES["slice_signatures"]:.0f} s '
    f'({N_WORKERS} workers); candidate pairs, per 1,000 documents, and '
    'scaled by (N/n)^2 to N = 10^6 (a measured count, not a corpus '
    'estimate: FineWeb is already deduplicated within its dump):')
R['cost'] = dict(n=n)
for br in (CHOSEN[1], (14, 8), (32, 4)):
    cand, rep = d2l.lsh_candidates(SLICE_SIGS, *br)
    say(f'  {br}: {len(cand):,} pairs, {len(cand) / (n / 1000):.2f} per '
        f'1,000, {len(cand) * (N / n) ** 2:.2e} scaled; largest bucket '
        f'{rep["largest"]} members, {len(rep["cut"])} cut to max_bucket')
    R['cost'][f'{br[0]}x{br[1]}'] = dict(candidates=len(cand),
                                         largest_bucket=rep['largest'],
                                         cut=len(rep['cut']))
```

At $(11, 11)$ a pair of similarity 0.3 becomes a candidate with probability $2
\times 10^{-5}$, at FineWeb's $(14, 8)$ with about $10^{-3}$, fifty times
more. For a million documents with 0.1% of their pairs at similarity 0.5, the
two settings expect about $3 \times 10^6$ and $3 \times 10^7$ candidates. On
our slice neither setting produces a single candidate, and even the loose
$(32, 4)$ finds only 104 pairs, about four per thousand documents, with no
bucket above six members. This is a measurement of an already deduplicated
corpus, not an estimate for a raw crawl, which is where the giant
buckets live.

### From Pairs to a Deduplicated Corpus <a id="subsec_lm_dedup_cluster" name="subsec_lm_dedup_cluster"></a>

Candidate pairs are not yet a corpus. Treat them as edges of a graph; the
*clusters* are its connected components, which `union_find_clusters` computes
in almost linear time. Clusters are transitive: if A resembles B and B
resembles C, all three land in one cluster even when A and C are below the
threshold, as with a chain of revisions of one page. Each cluster keeps one
document, and which one is a choice. We keep the one with the lowest index, so
that the result depends neither on the order of the pairs nor on a random
draw. Keeping the document with the highest quality score or the longest one
is also reasonable, and whichever rule is used belongs in the manifest. The
function `near_dedup` wraps shingling, signatures, banding and clusters in one
call, and [Instruction Data](24_chapter_lm-07-finetuning.md#sec_lm_instruction_data) uses it on instruction data.

Deduplication also needs a scope. FineWeb deduplicates each Common Crawl dump
on its own (Penedo et al., 2024). Its authors tried
deduplicating all dumps together and found that it did not improve the models
trained on the result: in the older dumps, the documents that survived global
deduplication made worse training data than those it removed. Global
deduplication sounds stricter and therefore better, and on their evidence it
is not. Our corpus is one archive range of one dump, so the question returns
only in the last exercise.

<a id="dedup-dedup-run" name="dedup-dedup-run"></a>

```python
%%tab pytorch
cand, rep = d2l.lsh_candidates(SLICE_SIGS, *BR)
LABELS = d2l.union_find_clusters(len(SLICE), cand)
keep = [i for i in range(len(SLICE)) if LABELS[i] == i]
t0 = time.perf_counter()
assert d2l.near_dedup(SLICE.text.tolist(), TAU, workers=N_WORKERS) == keep
TIMES['near_dedup'] = time.perf_counter() - t0
size = collections.Counter(LABELS.tolist())
FLAGGED = np.array([size[c] > 1 for c in LABELS])  # in a cluster of two+
say(f'slice, near_dedup(threshold={TAU}) at {BR}: {len(keep):,} of '
    f'{len(SLICE):,} kept; by role: ' + ', '.join(
        f'{role} {FLAGGED[(SLICE.role == role).to_numpy()].mean():.2%} in '
        'clusters' for role in ('stream', 'host_pair')))
R['dedup_run'] = dict(slice_kept=len(keep), slice_largest_bucket=rep[
    'largest'])

# our own crawl after quality filtering (c1) has not been deduplicated:
# clusters by size, with host counts and Jaccard ranges (no text, rule P1),
# at the setting chosen on the training pairs, which the manifest uses
c1_text = [d.text for d in C1]
c1_sigs = [d2l.minhash_signature(d2l.shingles(t), K) for t in c1_text]
c1_cand, c1_rep = d2l.lsh_candidates(c1_sigs, *CHOSEN[1])
c1_lab = d2l.union_find_clusters(len(C1), c1_cand)
c1_keep = [i for i in range(len(C1)) if c1_lab[i] == i]
c1_keep_d3 = d2l.near_dedup(c1_text, TAU)  # its default (b, r): D3's
c1_size = collections.Counter(c1_lab.tolist())
multi = {c: k for c, k in c1_size.items() if k > 1}
say(f'c1 at {CHOSEN[1]} (chosen on train; the manifest below): '
    f'{len(c1_keep):,} of {len(C1):,} kept; {len(multi)} clusters of two '
    f'or more ({sum(multi.values())} documents); largest bucket '
    f'{c1_rep["largest"]}, cut buckets: {c1_rep["cut"] or "none"}')
say(f'c1 by near_dedup(threshold={TAU}) at its default {BR}: '
    f'{len(c1_keep_d3):,} kept')
largest = sorted(multi, key=lambda c: (-multi[c], C1[c].id))[:5]
c1_sets = {}
for c in largest:
    members = np.flatnonzero(c1_lab == c)
    for i in members:
        c1_sets.setdefault(i, set(d2l.shingles(C1[i].text)))
    Js = [d2l.jaccard_exact(c1_sets[c], c1_sets[i]) for i in members[1:]]
    hosts = {d2l._url_host(C1[i].url) for i in members}
    say(f'  {len(members):>3} documents on {len(hosts)} host(s), J to the '
        f'representative {min(Js):.2f}-{max(Js):.2f}')
R['dedup_run'].update(c1_kept=len(c1_keep), c1_kept_d3=len(c1_keep_d3),
                      c1_clusters=len(multi),
                      c1_in_clusters=sum(multi.values()),
                      c1_largest=[multi[c] for c in largest])
```

The slice keeps all 26,000 documents, as expected after FineWeb's own
deduplication with a looser setting. Our crawl is different. At $(11, 11)$,
the setting chosen on the training pairs and the one the manifest uses, c1
keeps 1,014 of its 1,032 documents. Its 13 clusters hold 31 documents; the
largest is four copies of one page on three hosts, and the next ones are
copies within one site. The default of `near_dedup` is the equal-weight
optimum $(9, 13)$, because a library cannot know the reader's pairs, and it
keeps one document more.

#### Substring Duplicates <a id="subsec_lm_dedup_substring" name="subsec_lm_dedup_substring"></a>

MinHash compares whole documents, and some duplication lives in parts of them.
A footer of 60 words shared by two otherwise different pages of a few hundred
words each adds about 56 shared shingles and leaves $J$ near 0.1. No setting
of $(b, r)$ will flag such pairs, and none should, because the pages are
different, yet a model reads a footer on thousands of pages thousands of
times. Lee and colleagues (2022) found in C4, for example, one sentence of 61
words that occurred more than 60,000 times. Their *exact-substring*
deduplication finds every span of at least 50 tokens that occurs more than
once and removes all copies but one.

The tool is a *suffix array*: the starting positions of all suffixes of the
token sequence, sorted lexicographically. Two occurrences of a span start two
suffixes that begin with it, so they sort next to each other, and the repeats
appear as long common prefixes of neighbouring suffixes. The array `lcp`
stores the length of the prefix that each suffix in sorted order shares with
the previous one, and every entry of at least 50 marks a span of 50 tokens
that occurs twice. *Prefix doubling* sorts by the first token, then by the
first two as a pair of ranks, then by the first four, each round one sort of
integer pairs, so $\log n$ rounds of $O(n \log n)$ finish the job. Kasai's
algorithm computes `lcp` in $O(n)$, because the common prefix shrinks by at
most one from the suffix at $i$ to the one at $i + 1$. The production tool of
Lee and colleagues is written in Rust and builds the array over the whole
corpus, with memory that grows with it. Ours runs in NumPy on 2 MiB of the
slice, tokenized with the reference tokenizer of [Section 20.6](#sec_lm_tokenizers),
with a unique separator after every document so that no repeat crosses a
document boundary.

<a id="dedup-sa-def" name="dedup-sa-def"></a>

```python
%%tab pytorch
#@save
def suffix_array(ids):
    """The suffix array of an integer sequence by prefix doubling: sa[i] is
    the start of the i-th smallest suffix (a suffix that is a prefix of
    another sorts first). Ranks by the first 2^k tokens, sorted with
    np.lexsort, until all ranks differ: O(n log^2 n)."""
    ids = np.asarray(ids, dtype=np.int64)
    n = len(ids)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    rank = np.unique(ids, return_inverse=True)[1].astype(np.int64)
    k = 1
    while True:
        second = np.full(n, -1, dtype=np.int64)
        second[:n - k] = rank[k:] if k < n else second[:0]
        sa = np.lexsort((second, rank))
        r1, r2 = rank[sa], second[sa]
        new = np.empty(n, dtype=np.int64)
        new[sa] = np.concatenate([[0], np.cumsum(
            (r1[1:] != r1[:-1]) | (r2[1:] != r2[:-1]))])
        rank = new
        if rank[sa[-1]] == n - 1 or k >= n:
            return sa
        k *= 2

#@save
def lcp_array(ids, sa):
    """lcp[i] = the length of the longest common prefix of the suffixes
    sa[i - 1] and sa[i] (lcp[0] = 0), by Kasai's algorithm in O(n)."""
    s, sa = [int(v) for v in ids], [int(v) for v in sa]
    n = len(s)
    rank = [0] * n
    for i, p in enumerate(sa):
        rank[p] = i
    lcp, h = [0] * n, 0
    for i in range(n):
        if rank[i] > 0:
            j = sa[rank[i] - 1]
            while i + h < n and j + h < n and s[i + h] == s[j + h]:
                h += 1
            lcp[rank[i]] = h
            h = max(h - 1, 0)
        else:
            h = 0
    return np.array(lcp, dtype=np.int64)

#@save
def repeated_spans(ids, sa, lcp, min_len):
    """The maximal repeats of at least min_len tokens, as (start, length,
    count): every interval of the suffix array whose suffixes share a
    prefix of that length (found with a stack over lcp), kept if extending
    it one token to the left would not keep all its occurrences equal.
    start is the first position of an occurrence; longest first."""
    n, out, stack = len(sa), [], [(0, 0)]  # (lcp value, left bound)
    for i in range(1, n + 1):
        cur, lb = (int(lcp[i]) if i < n else 0), i - 1
        while cur < stack[-1][0]:
            length, lb = stack.pop()
            if length >= min_len:
                occ = sa[lb:i]
                left = {int(ids[p - 1]) if p > 0 else None for p in occ}
                if len(left) > 1 or None in left:
                    out.append((int(occ.min()), length, len(occ)))
        if cur > stack[-1][0]:
            stack.append((cur, lb))
    return sorted(out, key=lambda t: (-t[1], -t[2], t[0]))
```

<a id="dedup-substring" name="dedup-substring"></a>

```python
%%tab pytorch
rng = np.random.default_rng(0)
for _ in range(20):  # against the definition on short random strings
    x = rng.integers(0, 3, int(rng.integers(1, 400)))
    sa = d2l.suffix_array(x)
    assert sa.tolist() == sorted(range(len(x)), key=lambda i: x[i:].tolist())
    naive = [0] + [next((h for h in range(len(x)) if h >= len(x) - max(
        sa[i], sa[i - 1]) or x[sa[i] + h] != x[sa[i - 1] + h]))
                   for i in range(1, len(x))]
    assert d2l.lcp_array(x, sa).tolist() == naive

TOK = d2l.r2_tokenizer()  # the reference tokenizer (sec_lm_tokenizers)
order = SLICE.sort_values('id')
nbytes = np.cumsum([len(t.encode('utf-8')) for t in order.text])
sample = order.iloc[:int(np.searchsorted(nbytes, 2 * 2**20)) + 1]
doc_ids = d2l._doc_token_ids(TOK, sample.text.tolist())
seq = np.concatenate([np.append(np.asarray(t, dtype=np.int64), -1 - d)
                      for d, t in enumerate(doc_ids)])  # unique separators
starts = np.cumsum([0] + [len(t) + 1 for t in doc_ids])[:-1]
t0 = time.perf_counter()
sa = d2l.suffix_array(seq)
lcp = d2l.lcp_array(seq, sa)
spans = d2l.repeated_spans(seq, sa, lcp, 50)
TIMES['suffix_array'] = time.perf_counter() - t0
longest = np.maximum(lcp, np.append(lcp[1:], 0))  # per SA rank
cover = np.zeros(len(seq) + 1, dtype=np.int64)
for p, m in zip(sa[longest >= 50], longest[longest >= 50]):
    cover[p] += 1
    cover[p + m] -= 1
covered = np.cumsum(cover[:-1]) > 0
doc_of = np.searchsorted(starts, np.arange(len(seq)), side='right') - 1
n_cov = np.bincount(doc_of[covered], minlength=len(doc_ids))
touched = n_cov >= 50
flag = dict(zip(SLICE.id, FLAGGED))
in_mh = np.array([flag[i] for i in sample.id])
say(f'{len(sample):,} documents, {nbytes[len(sample) - 1] / 2**20:.2f} '
    f'MiB, {len(seq) - len(doc_ids):,} tokens: suffix array and LCP in '
    f'{TIMES["suffix_array"]:.1f} s; {len(spans):,} maximal repeats of 50+ '
    f'tokens covering {covered.mean():.2%} of the tokens')
for start, length, count in spans[:3]:
    d = doc_of[start]
    text = TOK.decode(seq[start:start + length].tolist()).replace('\n', ' ')
    say(f'  {length} tokens x {count} (from {sample.id.iloc[d][10:18]}…): '
        f'{text[:100]!r}')
say(f'documents with 50+ repeated tokens: {touched.sum()}; of these in a '
    f'MinHash cluster: {in_mh[touched].sum()}; MinHash-clustered '
    f'documents in the sample: {in_mh.sum()}')
say(ATTRIBUTION)
R['substring'] = dict(docs=len(sample), tokens=len(seq) - len(doc_ids),
                      spans=len(spans), covered=covered.mean(),
                      longest=[list(t[1:]) for t in spans[:3]],
                      touched=int(touched.sum()),
                      touched_minhash=int(in_mh[touched].sum()))
```

The sample has 627 documents and about 450,000 tokens, and the arrays take a
second or two. It contains three maximal repeats of at least 50 tokens,
covering 0.08% of its tokens: a blog's footer inviting readers to newer posts,
a function signature from a software manual, and the Fourth Amendment to the
Constitution of the United States. None of the four documents involved is in a
MinHash cluster. A sample this small cannot contain the 60,000-fold sentences,
but it shows the kind, and it shows a trap. Exact-substring deduplication
would delete the amendment from one of the two pages that quote it, whatever
that page was about. The same trap returns in decontamination.

#### Semantic Duplicates <a id="subsec_lm_dedup_semantic" name="subsec_lm_dedup_semantic"></a>

The third relative works in a different space. *SemDeDup* (Abbas and
colleagues, 2023) embeds every document, clusters the vectors with k-means,
and within each cluster removes a document whose cosine similarity to another
member exceeds $1 - \varepsilon$. The clusters do the job that bands do for
MinHash: they confine comparisons to documents that are already close, so a
pass costs $O(n^2/k)$ instead of $O(n^2)$ for $k$ clusters. The one difference
from MinHash is the similarity. Two texts close in embedding space can share
few words, and this is the point of the method. We use the Qwen3-Embedding
vectors that [Section 20.2](#sec_lm_quality_filtering) registered for the whole
stream ([Section 19.3](24_chapter_lm-02-encoders.md#sec_lm_text_embeddings) describes what such vectors encode),
the k-means of [Section 19.4](24_chapter_lm-02-encoders.md#sec_lm_retrieval) with 64 clusters, and remove a
document when an earlier member of its cluster is closer than the threshold.

<a id="dedup-semantic" name="dedup-semantic"></a>

```python
%%tab pytorch
emb = np.load(d2l.lm_artifact('lm-data-emb-qwen3emb-v1'))
assert (emb['stream_ids'] == STREAM_S.id.to_numpy().astype(str)).all()
sub = np.arange(len(STREAM_S))  # the whole stream (vectors registered)
X = emb['stream'][sub].astype(np.float64)  # k-means casts to float32
X /= np.linalg.norm(X, axis=1, keepdims=True)
_, assign = d2l.kmeans(X, 64, seed=0)
assign = assign.numpy()
best_sim, partner = np.full(len(sub), -1.0), np.full(len(sub), -1)
for c in range(64):  # within a cluster: the most similar earlier document
    m = np.flatnonzero(assign == c)
    if len(m) < 2:
        continue
    sim = X[m] @ X[m].T
    sim[np.triu_indices(len(m))] = -np.inf
    best_sim[m[1:]] = sim[1:].max(axis=1)
    partner[m[1:]] = m[sim[1:].argmax(axis=1)]
mh = np.array([flag[i] for i in STREAM_S.id.iloc[sub]])
q = np.quantile(best_sim[best_sim > -1], [0.5, 0.99, 1.0])
say(f'{len(sub):,} stream documents in 64 clusters; cosine to the most '
    f'similar earlier member: median {q[0]:.3f}, 99th percentile '
    f'{q[1]:.3f}, largest {q[2]:.3f}')
rows, before = [], np.zeros(len(sub), dtype=bool)
for eps in (0.05, 0.1, 0.15, 0.2, 0.3):
    gone = best_sim > 1 - eps
    rows.append(dict(eps=eps, removed=int(gone.sum()), fraction=gone.mean(),
                     also_minhash=int((gone & mh).sum())))
    new = np.flatnonzero(gone & ~before)  # removed first at this eps
    before = gone
    for j in new[np.argsort(best_sim[new])][:2]:  # nearest the threshold
        x, z = STREAM_S.id.iloc[sub[j]], STREAM_S.id.iloc[sub[partner[j]]]
        J_xz = d2l.jaccard_exact(d2l.shingles(TEXT[x]), d2l.shingles(TEXT[z]))
        say(f'eps {eps}: cosine {best_sim[j]:.3f}, J {J_xz:.2f}\n    '
            f'{TEXT[x][:90]!r}\n    {TEXT[z][:90]!r}')
SEM = pd.DataFrame(rows)
say(SEM.round(5).to_string(index=False))
say(f'documents in MinHash clusters among them: {mh.sum()}')
say(ATTRIBUTION)
R['semantic'] = dict(SEM.round(6).to_dict('list'), n=len(sub),
                     cos_quantiles=q.round(6).tolist())
```

The median cosine of a document to its most similar earlier neighbour is 0.46,
the 99th percentile 0.70 and the largest 0.94. These numbers belong to this
embedder, and so must $\varepsilon$: a threshold that removes nothing here
could remove a great deal under a model whose cosines between unrelated texts
sit at 0.8, and SemDeDup's values do not transfer to ours. At $\varepsilon =
0.1$ the method removes one document, a genuine near-duplicate that MinHash
missed: two pages from one template about signing files, at cosine 0.94 and $J
= 0.17$, whose wording was varied phrase by phrase. From $\varepsilon = 0.15$
on it removes something else, different pages on one topic: online gambling,
essay-writing services, plumbers' advice on frozen pipes, surfing in Ericeira,
all at $J$ near 0. At $\varepsilon = 0.3$ it removes 181 documents, 0.9% of
the stream. Whether a second article about frozen pipes should go is a
question about how much of each topic a corpus should hold. D4 (Tirumala and
colleagues, 2023) builds on SemDeDup to select documents for diversity, and
[Section 20.4](#sec_lm_data_mixtures) takes up the question of proportions with
training runs.

### Decontamination <a id="subsec_lm_dedup_decontam" name="subsec_lm_dedup_decontam"></a>

The duplicates that matter most are not pages copied from each other but test
items copied into training data. [Contamination and Perturbed Variants](24_chapter_lm-01-pretrained.md#subsec_lm_eval_contamination) looked
at this from the model's side, comparing accuracy on GSM8K problems with
accuracy on variants of them. Here we look from the data's side:
*decontamination* removes training text that overlaps evaluation items before
any model sees it. The authors of GPT-3 (Brown, 2020) looked for
overlapping sequences of 13 words, ignoring case and punctuation, between
their training data and their test sets and removed overlapping documents from
training. A bug in the filter left part of the overlap in place, and their
paper measured its effect rather than retrain. We build the same test as an
index: every 13-word sequence of every test item, normalized like the shingles
and hashed, is stored with the item's id, and a document is looked up by its
own 13-word sequences.

The index misses some things by construction. A paraphrase shares no long
sequence with its source, a translation shares none at all, a problem with
changed numbers breaks every 13-gram that contains a number, and an item
shorter than 13 words has no 13-gram to find. To measure what it finds we need
leaks whose location we know, so we plant them. We draw 100 test items from
each of GSM8K, ARC-Challenge and MMLU and insert each in three forms into 900
different documents of the stream: *verbatim* (the question, its lettered
options and an answer line), *reformatted* by rule (lower case, spacing and
punctuation changed, options in reverse order with new letters), and
*paraphrased* by a language model. A further 1,000 documents stay untouched as
controls. The paraphrases themselves are examined after the two detectors.

<a id="dedup-index-def" name="dedup-index-def"></a>

```python
%%tab pytorch
#@save
class NgramIndex:
    """Hashed word n-grams of indexed texts, for decontamination: a key is
    blake2b (8 bytes) of n consecutive NFC-lowercased \\w+ words joined by
    one space, so casing, punctuation and spacing do not matter."""
    def __init__(self, n=13):
        self.n, self.keys = n, {}

    def _grams(self, text):
        w = d2l.shingles(text, 1)  # the words, as the shingles see them
        return {hashlib.blake2b(' '.join(w[i:i + self.n]).encode('utf-8'),
                                digest_size=8).digest()
                for i in range(len(w) - self.n + 1)}

    def add(self, text, tag):
        for g in self._grams(text):
            self.keys.setdefault(g, set()).add(tag)
        return self

    def query(self, text):
        """[(tag, number of the text's distinct n-grams in tag's text)],
        most hits first."""
        hits = collections.Counter()
        for g in self._grams(text):
            hits.update(self.keys.get(g, ()))
        return sorted(hits.items(), key=lambda t: (-t[1], str(t[0])))
```

<a id="dedup-decontam-ngram" name="dedup-decontam-ngram"></a>

```python
%%tab pytorch
t0 = time.perf_counter()
ITEMS = d2l.benchmark_items()
ITEM_POS = {it['item_id']: i for i, it in enumerate(ITEMS)}
INDEX = d2l.NgramIndex(N_GRAM)
for it in ITEMS:
    INDEX.add(it['text'], it['item_id'])
TIMES['index'] = time.perf_counter() - t0
words = lambda t: len(d2l.shingles(t, 1))
short = collections.Counter(it['benchmark'] for it in ITEMS
                            if words(it['text']) < N_GRAM)
qshort = collections.Counter(it['benchmark'] for it in ITEMS
                             if words(it['question']) < N_GRAM)
n_items = collections.Counter(it['benchmark'] for it in ITEMS)
assert dict(n_items) == dict(gsm8k=1319, arc=1172, mmlu=14042), n_items
say(f'{len(ITEMS):,} test items ({dict(n_items)}), {len(INDEX.keys):,} '
    f'distinct {N_GRAM}-grams, built in {TIMES["index"]:.0f} s')
for bench in n_items:
    say(f'  {bench}: {short[bench]} items with fewer than {N_GRAM} words '
        f'(question and answer), {qshort[bench]} with a shorter question')
R['decontam'] = dict(items=dict(n_items), short=dict(short),
                     short_question=dict(qshort))
PLANTS_KEY, PLANTS_FILE = ARTIFACTS['dedup-plants']
if PLANTS_PENDING:
    say('the plants are made in this run (below); the detectors run '
        'once they are registered')
else:
    PLANTS_PATH = d2l.lm_artifact(PLANTS_KEY)
    with open(PLANTS_PATH, encoding='utf-8') as f:
        PLANTS = [json.loads(line) for line in f]
    DOCS = d2l.contam_documents(PLANTS, STREAM_S)
    HITS = {r['doc_id']: INDEX.query(DOCS[r['doc_id']]) for r in PLANTS}
    PL = pd.DataFrame(PLANTS)
    PL['ngram_found'] = [r['item_id'] in dict(HITS[r['doc_id']])
                         for r in PLANTS]
    PL['ngram_any'] = [bool(HITS[r['doc_id']]) for r in PLANTS]
    rows = []
    for (bench, form), g in PL[PL.form != 'control'].groupby(
            ['benchmark', 'form']):
        k = int(g.ngram_found.sum())
        rows.append(dict(benchmark=bench, form=form, n=len(g), found=k,
                         recall=k / len(g), lo=d2l.wilson_ci(k, len(g))[0],
                         hi=d2l.wilson_ci(k, len(g))[1]))
    DECON = pd.DataFrame(rows)
    ctrl = PL[PL.form == 'control']
    fp = int(ctrl.ngram_any.sum())
    say('\n13-gram index: planted items found, by benchmark and form')
    say(DECON.round(3).to_string(index=False))
    say(f'controls flagged: {fp} of {len(ctrl)} (Wilson 95% interval '
        f'{d2l.wilson_ci(fp, len(ctrl))[0]:.4f}-'
        f'{d2l.wilson_ci(fp, len(ctrl))[1]:.4f})')
    for _, r in ctrl[ctrl.ngram_any].iterrows():  # look at the span
        tag = HITS[r.doc_id][0][0]
        grams = set(d2l.shingles(ITEMS[ITEM_POS[tag]]['text'], N_GRAM))
        span = next(g for g in d2l.shingles(DOCS[r.doc_id], N_GRAM)
                    if g in grams)
        say(f'  control {r.doc_id[10:18]}… shares {HITS[r.doc_id][0][1]} '
            f'{N_GRAM}-gram(s) with {tag}, e.g. {span!r}')
    exact_forms = DECON[DECON.form.isin(['verbatim', 'reformat'])]
    assert (exact_forms.found == exact_forms.n).all(), 'a missed plant: a bug'
    R['decontam'].update(ngram=DECON.round(6).to_dict('list'),
                         ngram_fp=fp, n_controls=len(ctrl))
```

The index holds 633,848 distinct 13-grams of 16,533 test items, and it has
blind spots before any plant is placed: 102 ARC-Challenge items and 1,589 MMLU
items are shorter than 13 words even with their answer, and 304 and 4,080 of
their questions are shorter on their own. No leak of these can be found this
way. The plants were drawn from items whose question has at least 13 words, so
that a missed verbatim plant would be a bug.

All 300 verbatim and all 300 reformatted plants are found. The second result
says less than it seems. The index ignores case, spacing and punctuation, and
reversing the options keeps each option's words, so the reformatted form is
found by construction; its recall of 1 shows that the normalization works. The
paraphrases are a different matter, 0, 2 and 6 of 100. A 13-gram detector
finds copies and nothing else.

One control is flagged. The page quotes "we hold these truths to be self
evident that all men are created", and so does MMLU item 3828. A rule that
removes every overlapping document deletes every page that quotes the
Declaration of Independence or a famous poem, because benchmarks quote them
too. Before removing a document, look at the span.

Why do leaked items and duplicates deserve this effort? Language models
reproduce text they have seen often. Carlini and colleagues
(Carlini et al., 2021) extracted hundreds of verbatim
sequences from GPT-2's training data, among them names, phone numbers and
code, and later work by the same group found that the share of training data a
model reproduces grows with the model's size, with the number of copies of a
sequence and with the length of the prompt. Lee and colleagues found that
models trained on their deduplicated corpora emit memorized text about ten
times less often. Deduplication is a privacy measure as well as a quality
measure, and [Safety Evaluation and Red-Teaming](24_chapter_lm-08-rl.md#sec_lm_safety) measures extraction on a model whose
training data is known. An overlap, however, is evidence of leakage and not of
memorization: a model can see an item once and not learn it, and what a leak
did to a score can only be measured on the model, as in
[Contamination and Perturbed Variants](24_chapter_lm-01-pretrained.md#subsec_lm_eval_contamination).

A paraphrase keeps the meaning of an item, and meaning is what embeddings
measure. The second detector cuts every document into windows of 128 words
starting every 64 words, so that a short item is not lost in a long page, and
scores each window by the cosine of its closest test item; a document's score
is its best window's. The threshold is the 99th percentile of the 1,000
controls, a false-positive budget of 1%, and since a threshold fits the
documents it was set on, the false positives are counted on 1,000 other
untouched documents. The fair comparison for the paraphrases is the verbatim
form under the same detector, its ceiling, not a recall of 1. The vectors were
made once on a GPU; the cell checks 16 of them on the CPU.

<a id="dedup-decontam-emb" name="dedup-decontam-emb"></a>

```python
%%tab pytorch
EMB_KEY, EMB_FILE = ARTIFACTS['dedup-emb']
LIVE_COS_MIN = 0.999  # CPU fp32 against the registered GPU vectors
SIZE, STRIDE = 128, 64  # words per window, words between window starts
if not PLANTS_PENDING:
    # held-out controls: the threshold is set on the plants file's controls
    # and its false positives are counted on 1,000 other untouched documents
    used = {r['doc_id'] for r in PLANTS}
    HOLDOUT = sorted((i for i in STREAM_S.id if i not in used), key=lambda
                     i: hashlib.sha256(i.encode('utf-8')).hexdigest())[:1000]
    WIN = [(r['doc_id'], s, t) for r in PLANTS
           for s, t in d2l.word_windows(DOCS[r['doc_id']], SIZE, STRIDE)]
    WIN += [(i, s, t) for i in HOLDOUT
            for s, t in d2l.word_windows(TEXT[i], SIZE, STRIDE)]
    with open(PLANTS_PATH, 'rb') as f:
        plants_sha1 = hashlib.sha1(f.read()).hexdigest()
    if 'dedup-emb' in RERUN:
        t0 = time.perf_counter()
        arrays = dict(
            item_ids=np.array([it['item_id'] for it in ITEMS]),
            items=d2l.embed_docs([it['text'] for it in ITEMS], EMBEDDER),
            win_doc=np.array([w[0] for w in WIN]),
            win_start=np.array([w[1] for w in WIN], dtype=np.int64),
            windows=d2l.embed_docs([w[2] for w in WIN], EMBEDDER),
            holdout_ids=np.array(HOLDOUT), plants_sha1=np.array(plants_sha1),
            made_by=np.array(f'{EMBEDDER}@'
                             f'{d2l.HF_ENCODER_REVISIONS[EMBEDDER]} '
                             'max_len=512 pool=last bf16'))
        say(f'embedded {len(ITEMS):,} items and {len(WIN):,} windows in '
            f'{time.perf_counter() - t0:.0f} s, {d2l.lm_peak()}')
        def write(path):
            members = {}
            for k, v in arrays.items():
                buf = io.BytesIO()
                np.save(buf, v, allow_pickle=False)
                members[k + '.npy'] = buf.getvalue()
            d2l.lm_write_zip(path, members)
        d2l.lm_save_rerun(EMB_FILE, write)
    E = dict(np.load(d2l.lm_artifact(
        EMB_KEY, EMB_FILE if 'dedup-emb' in RERUN else None)))
    assert E['item_ids'].tolist() == [it['item_id'] for it in ITEMS]
    assert E['win_doc'].tolist() == [w[0] for w in WIN]
    assert E['win_start'].tolist() == [w[1] for w in WIN]
    assert E['holdout_ids'].tolist() == HOLDOUT
    assert str(E['plants_sha1']) == plants_sha1, 'vectors of other plants'
    # float64 products: the same on any CPU and thread count up to rounding
    Iv, Wv = E['items'].astype(np.float64), E['windows'].astype(np.float64)
    top = np.concatenate([(w @ Iv.T).max(axis=1) for w in np.array_split(
        Wv, max(1, len(Wv) // 2048))])  # each window's best item
    doc_top = pd.Series(top).groupby(E['win_doc']).max()
    win_of = collections.defaultdict(list)
    for j, d in enumerate(E['win_doc'].tolist()):
        win_of[d].append(j)
    PL['emb_top'] = PL.doc_id.map(doc_top)
    planted = PL[PL.form != 'control'].copy()
    planted['emb_own'] = [  # the document's best window against its item
        float((Wv[win_of[r.doc_id]] @ Iv[ITEM_POS[r.item_id]]).max())
        for _, r in planted.iterrows()]
    planted['words'] = [len(t.split()) for t in planted.text]
    first = [len(DOCS[r.doc_id][:int(r.char_start)].split())
             for _, r in planted.iterrows()]  # the plant's first word
    planted['fits'] = [any(s <= w0 and w0 + n <= s + SIZE
                           for s in E['win_start'][win_of[d]])
                       for d, w0, n in zip(planted.doc_id, first,
                                           planted.words)]
    calib = PL[PL.form == 'control'].emb_top
    THR = float(np.quantile(calib, 0.99))
    held = doc_top.loc[HOLDOUT]
    fp = int((held > THR).sum())
    fp_lo, fp_hi = d2l.wilson_ci(fp, len(held))
    planted['found'] = planted.emb_own > THR
    rows = []
    for _, g in itertools.chain(
            planted.groupby(['form', 'fits']),
            ((k, g.assign(fits='all')) for k, g in planted.groupby('form'))):
        k = int(g.found.sum())
        lo, hi = d2l.wilson_ci(k, len(g))
        rows.append(dict(form=g.form.iloc[0], fits=g.fits.iloc[0], n=len(g),
                         found=k, recall=k / len(g), lo=lo, hi=hi,
                         median_words=g.words.median(),
                         ngram=PL.loc[g.index].ngram_found.mean()))
    EMBT = pd.DataFrame(rows)
    say(f'embedding detector: {len(WIN):,} windows of {SIZE} words every '
        f'{STRIDE}; threshold {THR:.4f} (99th percentile of the '
        f'{len(calib):,} controls of the plants file); held-out controls '
        f'above it: {fp} of {len(held):,} (Wilson 95% interval '
        f'{fp_lo:.4f}-{fp_hi:.4f})')
    say('recall by form; fits: some window holds the whole plant')
    say(EMBT.round(3).to_string(index=False))

    texts = [it['text'] for it in ITEMS[:8]] + [w[2] for w in WIN[:8]]
    live = d2l.embed_docs(texts, EMBEDDER, device='cpu').astype(np.float32)
    reg = np.concatenate([E['items'][:8], E['windows'][:8]]).astype(
        np.float32)
    cos = np.sum(live * reg, 1) / np.linalg.norm(live, axis=1) / \
        np.linalg.norm(reg, axis=1)
    say(f'live check, 8 items and 8 windows on the CPU: cosine to the '
        f'registered vectors min {cos.min():.4f}')
    assert cos.min() >= LIVE_COS_MIN
    R['decontam_emb'] = dict(
        table=json.loads(EMBT.to_json(orient='records')), thr=THR,
        n_calibrate=len(calib), n_holdout=len(held), fp=fp,
        fp_ci=[fp_lo, fp_hi], n_windows=len(WIN), size=SIZE, stride=STRIDE)
```

The held-out controls confirm the budget: 7 of 1,000 are above the threshold.
The detector finds 0.42 of the paraphrases, about two in five, with an
interval of $[0.37, 0.48]$, against 0.49 of the verbatim plants and 0.54 of
the reformatted ones. Paraphrasing costs it little. What limits it is
dilution, as the split by length shows. About 20 plants per form are too long
for any window to hold whole, most of them over 100 words; they fill their
windows, and 95% to 100% of them are found. The other 280 or so have a median
under 50 words, share their window with about 80 words of the host page, and
only 38% to 51% are found. Smaller windows would help the short plants and add
false positives, since every window is another chance to resemble some test
item by accident. We keep this detector out of the pipeline: at its budget it
would remove about one innocent document in a hundred to find fewer than half
of the plants, which makes it a tool for reviewing a corpus rather than for
filtering one.

The planted set is an artifact of its own. Its 300 items were drawn with a
fixed seed from items whose question has at least 13 words and whose page form
has at most 180, and each form was inserted as a line of its own at a sentence
start of a stream document. Qwen3.5-4B wrote the paraphrases once, with
thinking off and greedy decoding, and the prompt's hash and the model's
revision are stored in every row. It takes two prompts. A prompt that mentions
answer options at all makes this model invent four options for GSM8K problems,
which have none, so pages with lettered options and pages without get
different instructions. Detection is by n-grams and embeddings, so no model
grades its own paraphrases. GSM8K and MMLU are under the MIT licence and
ARC-Challenge under CC BY-SA 4.0, whose share-alike term is the reason the
planted items live in a file of their own with its licence stated.

<a id="dedup-plants" name="dedup-plants"></a>

```python
%%tab pytorch
# one prompt for pages with lettered options (ARC, MMLU) and one for pages
# without (GSM8K): a prompt that mentions options at all made Qwen3.5-4B
# invent four options for 15-33 of the 100 GSM8K questions
PARAPHRASE_PROMPTS = dict(
    options='Rewrite the following test question so that it asks the same '
    'thing in different words. Change the wording and the sentence '
    'structure of the question and of each answer option. Keep every '
    'number as it is written, keep the options in the same order with the '
    'same letters, and keep the final answer line unchanged. Write only '
    'the rewritten question.\n\n{text}',
    plain='Rewrite the following word problem so that it asks the same '
    'thing in different words. Change the wording and the sentence '
    'structure. Keep every number as it is written, and keep the final '
    'answer line unchanged. Write only the rewritten problem.\n\n{text}')
PROMPT_SHA = hashlib.sha256(json.dumps(
    PARAPHRASE_PROMPTS, sort_keys=True).encode('utf-8')).hexdigest()
opts = lambda t: len(re.findall(r'(?m)^\s*\(?[A-J][).]\s', t))
if PLANTS_PENDING:
    model, tok = d2l.load_hf(PARAPHRASER)

    def paraphrase(texts):
        t0 = time.perf_counter()
        gens = d2l.generate(model, tok, [[{
            'role': 'user', 'content': PARAPHRASE_PROMPTS[
                'options' if opts(t) else 'plain'].format(text=t)}]
            for t in texts], max_new_tokens=256, chat=True,
            enable_thinking=False, batch_size=16)
        assert not any('<think>' in g.text for g in gens)
        cut = sum(g.finish_reason == 'length' for g in gens)
        say(f'{len(gens)} paraphrases in {time.perf_counter() - t0:.0f} s,'
            f' {cut} cut at 256 tokens, {d2l.lm_peak()}')
        assert cut == 0, 'a paraphrase was cut: raise max_new_tokens'
        return [g.text.strip() for g in gens]

    PLANTS = d2l.make_plants(ITEMS, STREAM_S, paraphrase, seed=0,
                             prompt_sha256=PROMPT_SHA,
                             model_revision=d2l.HF_REVISIONS[PARAPHRASER])
    del model
    d2l.lm_free()
    d2l.lm_save_rerun(PLANTS_FILE, lambda f: d2l.write_jsonl(f, PLANTS))
PL0 = pd.DataFrame(PLANTS)
say(PL0.groupby(['form', 'benchmark'], dropna=False).size().unstack(
    fill_value=0).to_string())
para = PL0[PL0.form == 'paraphrase']
stale = ((para.prompt_sha256 != PROMPT_SHA)
         | (para.model_revision != d2l.HF_REVISIONS[PARAPHRASER])).sum()
say(f'paraphrases written with these prompts and {PARAPHRASER}@'
    f'{d2l.HF_REVISIONS[PARAPHRASER][:8]}: {len(para) - stale} of '
    f'{len(para)}')
assert stale == 0, 'the plants were made with another prompt or model'
# what the paraphraser wrote, printed and never filtered on: 5-gram overlap
# with the verbatim page (an echo is near 1), empty outputs, a lost answer
# line, a changed set of numbers (GSM8K's answers depend on them)
verb = PL0[PL0.form == 'verbatim'].set_index('item_id').text
nums = lambda t: sorted(re.findall(r'\d+(?:\.\d+)?', t.replace(',', '')))
rows = []
for bench, g in para.groupby('benchmark'):
    v = verb.loc[g.item_id].tolist()
    J_vp = [d2l.jaccard_exact(d2l.shingles(a), d2l.shingles(b))
            for a, b in zip(v, g.text)]
    rows.append(dict(
        benchmark=bench, n=len(g), J_median=np.median(J_vp),
        J_max=max(J_vp), blank=int((g.text.str.strip() == '').sum()),
        no_answer_line=sum(not re.search(r'(?im)^\s*answer\s*:', t)
                           for t in g.text),
        numbers_changed=sum(nums(a) != nums(b) for a, b in zip(v, g.text)),
        options_added=sum(opts(b) > opts(a) for a, b in zip(v, g.text))))
PCHK = pd.DataFrame(rows)
say('\nparaphrases against their verbatim pages (5-gram Jaccard):')
say(PCHK.round(3).to_string(index=False))
assert PCHK.blank.sum() == 0, 'an empty paraphrase'
R['plants'] = dict(check=json.loads(PCHK.to_json(orient='records')))
first = PL0[PL0.benchmark == 'arc'].item_id.iloc[0]
for _, r in PL0[PL0.item_id == first].iterrows():
    say(f'\n{r.form}:\n' + textwrap.fill(textwrap.shorten(
        r.text, 300, placeholder=' …'), 96, initial_indent='  ',
        subsequent_indent='  '))
say('\nItem: ARC-Challenge test, allenai/ai2_arc (CC BY-SA 4.0)')
```

The three forms of the ARC item show what the paraphraser does: it keeps the
question and the answer and changes almost every phrase, so that "a cat has a
kitten with a broken leg" becomes "a feline offspring is born with a fractured
limb". The check table, printed and never used to filter, says the same for
all 300: the median 5-gram $J$ between a paraphrase and its verbatim page is
between 0.01 and 0.06, and no paraphrase is empty, lost its answer line or
gained options. Two departures remain. In 26 of the 100 GSM8K paraphrases the
set of digits changed, mostly because numbers were written as words ("two
dozen"), which leaves the problem the same and hides it from the 13-gram
index. One MMLU "paraphrase" repeats its item unchanged. Removing such rows
after seeing the detectors' results would tune the test to the detectors, so
they stay.

Planted paraphrases are not a hypothetical worry. Yang and colleagues (2023)
showed that test items rephrased by a language model pass n-gram
decontamination and that a 13B model trained on them reaches scores on the
original benchmarks far above its ability. The perturbed variants of
GSM-Symbolic (Mirzadeh et al., 2025), used in
[Contamination and Perturbed Variants](24_chapter_lm-01-pretrained.md#subsec_lm_eval_contamination), attack the problem from the other end,
with problems that a model cannot have seen.

#### The Version-1 Manifest <a id="subsec_lm_dedup_manifest" name="subsec_lm_dedup_manifest"></a>

The teaching pipeline ends with three stages on c1. `exact_dedup` keeps the
first document of each hash of the NFC text, in c0 order. `minhash_dedup`
clusters the rest at $(11, 11)$, the setting chosen on the training pairs, and
keeps the lowest index of each cluster. `decontam` removes documents with a
13-gram of any test item and charges each to the benchmark of its first hit.
The result is c2. The manifest `lm-corpus-manifest-v1` records all nine stages
from the archive range of [Section 20.1](#sec_lm_crawl) on, with parameters, counts
and hashes, and every step is deterministic: no salted hash, fixed hash seeds,
lowest index per cluster, documents in their order. The cell builds c2 twice,
computing the signatures with one process and with four, and compares the
manifest hashes. Token counts are of the reference tokenizer; for the first
stages they are of the c0 text, which is the text after personal data was
removed. `lm-c2-docs-v1` holds, for every c0 document, whether it is kept, the
stage that dropped it, the reason and the document it copied, without text.

<a id="dedup-c2" name="dedup-c2"></a>

```python
%%tab pytorch
QRES = json.load(open(d2l.lm_artifact('lm-data-quality-results-v1')))
C1M = QRES['c1_manifest']
assert d2l.docs_hash(C1) == C1M['stages'][-1]['out_hash']
NTOK = dict(zip((d.id for d in C0), map(len, d2l._doc_token_ids(
    TOK, [d.text for d in C0]))))
tokens = lambda docs: sum(NTOK[d.id] for d in docs)
BENCH = dict(gsm8k=d2l.DATA_HUB['gsm8k-test'][1],
             arc=d2l.DATA_HUB['arc-challenge-test'][1],
             mmlu=d2l.EVAL_TASKS['mmlu'].revision)
B2, R2 = CHOSEN[1]

def build_c2(workers):
    """c1 -> exact_dedup -> minhash_dedup -> decontam: the manifest and one
    row per c0 document (keep, first dropping stage, reason, kept copy)."""
    m = d2l.CorpusManifest('lm-corpus-v1', C1M['sources'], C1M['stages'])
    drop = {d.id: ('heuristics', FLAGS[d.id]['codes'][0], None)
            for d in C0 if FLAGS[d.id]['codes']}
    seen, exact = {}, []
    for d in C1:
        h = nfc_sha256(d.text)
        if h in seen:
            drop[d.id] = ('exact_dedup', 'exact', seen[h])
        else:
            seen[h] = d.id
            exact.append(d)
    m.add_stage('exact_dedup', dict(key='sha256(NFC text)',
                                    keep='first in c0 order'),
                len(C1), len(exact), {'exact': len(C1) - len(exact)},
                d2l.docs_hash(C1), d2l.docs_hash(exact),
                impl='hashlib.sha256', tokens_out=tokens(exact))
    sigs = d2l._minhash_texts([d.text for d in exact], K, (0xD2,), 5,
                              workers)[0xD2]
    pairs, rep = d2l.lsh_candidates(sigs, B2, R2)
    lab = d2l.union_find_clusters(len(exact), pairs)
    near = [d for i, d in enumerate(exact) if lab[i] == i]
    for i, d in enumerate(exact):
        if lab[i] != i:
            drop[d.id] = ('minhash_dedup', 'near_dup', exact[lab[i]].id)
    m.add_stage('minhash_dedup', dict(
        ngram=5, k=K, b=B2, r=R2, seed=0xD2, threshold=TAU, max_bucket=1000,
        keep='lowest index of a cluster', cut_buckets=len(rep['cut'])),
                len(exact), len(near), {'near_dup': len(exact) - len(near)},
                d2l.docs_hash(exact), d2l.docs_hash(near),
                impl='d2l.minhash_signature, lsh_candidates, '
                'union_find_clusters', tokens_out=tokens(near))
    clean, charged = [], collections.Counter()
    for d in near:
        hit = INDEX.query(d.text)
        if hit:
            bench = ITEMS[ITEM_POS[hit[0][0]]]['benchmark']
            charged[bench] += 1
            drop[d.id] = ('decontam', bench, hit[0][0])
        else:
            clean.append(d)
    m.add_stage('decontam', dict(n=N_GRAM, key='blake2b-8 of lowercased '
                                 'word 13-grams', items=dict(n_items),
                                 sources=BENCH, charge='first hit'),
                len(near), len(clean), dict(charged), d2l.docs_hash(near),
                d2l.docs_hash(clean), impl='d2l.NgramIndex',
                tokens_out=tokens(clean))
    rows = [dict(id=d.id, keep=d.id not in drop,
                 stage=drop.get(d.id, (None,) * 3)[0],
                 reason=drop.get(d.id, (None,) * 3)[1],
                 copy_of=drop.get(d.id, (None,) * 3)[2]) for d in C0]
    return m, rows

t0 = time.perf_counter()
MAN, C2_ROWS = build_c2(1)
TIMES['c2_1'] = time.perf_counter() - t0
t0 = time.perf_counter()
man4, rows4 = build_c2(4)
TIMES['c2_4'] = time.perf_counter() - t0
say(f'manifest SHA-256 with 1 worker {MAN.sha256()[:16]}… '
    f'({TIMES["c2_1"]:.0f} s), with 4 workers {man4.sha256()[:16]}… '
    f'({TIMES["c2_4"]:.0f} s)')
assert man4.sha256() == MAN.sha256() and rows4 == C2_ROWS
assert [s['name'] for s in MAN.stages] == [
    'extract', 'lang_id', 'nfc', 'pii', 'heuristics', 'edu_score',
    'exact_dedup', 'minhash_dedup', 'decontam']
if not c1_rep['cut']:  # the same clusters as the c1 report above
    assert MAN.stages[-2]['n_out'] == len(c1_keep)
# c0 holds the text after pii, so the first stages' counts are of that text
tok_after = dict(lang_id=tokens(C0), nfc=tokens(C0), pii=tokens(C0),
                 heuristics=tokens(C1), edu_score=tokens(C1))
def top_drops(drops, n=3):
    items = sorted(drops.items(), key=lambda kv: -kv[1])
    text = ', '.join(f'{k} {v}' for k, v in items[:n]) or '—'
    return text + (f' (+{len(items) - n} more)' if len(items) > n else '')

FUNNEL = pd.DataFrame([dict(
    stage=s['name'], n_in=s['n_in'], n_out=s['n_out'],
    tokens_out=s['tokens_out'] or tok_after.get(s['name']),
    tokens_of='c0 text' if s['name'] in ('lang_id', 'nfc', 'pii') else
    'output', drops=top_drops(s['drops'], 2)) for s in MAN.stages])
FUNNEL['tokens_out'] = FUNNEL.tokens_out.astype('Int64')
FUNNEL.loc[FUNNEL.tokens_out.isna(), 'tokens_of'] = '—'
say(FUNNEL.to_string(index=False))
print('\n' + MAN.to_card())
C2_KEY, C2_FILE = ARTIFACTS['dedup-c2']
MAN_KEY, MAN_FILE = ARTIFACTS['dedup-manifest']
if 'dedup-c2' in RERUN:
    d2l.lm_save_rerun(C2_FILE, lambda f: d2l.write_docs(f, C2_ROWS))
elif RERUN and C2_KEY not in d2l.DATA_HUB:
    say(f'{C2_KEY} is not registered yet: nothing to compare with')
else:
    with gzip.open(d2l.lm_artifact(C2_KEY), 'rt') as f:
        reg = [json.loads(line) for line in f]
    same = sorted(reg, key=lambda r: r['id']) == sorted(
        C2_ROWS, key=lambda r: r['id'])
    say(f'against {C2_KEY}: {"identical" if same else "DIFFERENT"}')
    assert same
if 'dedup-manifest' in RERUN:
    d2l.lm_save_rerun(MAN_FILE, MAN.save)
elif RERUN and MAN_KEY not in d2l.DATA_HUB:
    say(f'{MAN_KEY} is not registered yet: nothing to compare with')
else:
    with open(d2l.lm_artifact(MAN_KEY), 'rb') as f:
        reg_sha = hashlib.sha256(f.read()).hexdigest()
    say(f'against {MAN_KEY}: SHA-256 '
        f'{"identical" if reg_sha == MAN.sha256() else "DIFFERENT"}')
    assert reg_sha == MAN.sha256()
R['c2'] = dict(manifest_sha256=MAN.sha256(),
               funnel=json.loads(FUNNEL.to_json(orient='records')),
               kept=sum(r['keep'] for r in C2_ROWS))
```

The two manifests have the same SHA-256, and so do the registered ones. The
funnel shows how small deduplication's part is in one archive range: of 1,032
documents, 12 exact and 6 near-duplicates go, about 0.6% of the tokens, and
the decontamination stage removes nothing, since our range holds no 13-gram of
these test sets. It may still hold paraphrases, which the 13-gram index cannot
see. On a quarter of one archive file a page rarely meets its copy; across a
whole dump it meets it often, which is why deduplication removes far more at
the scale of FineWeb. Of 9,731 records, 1,014 documents with 918,627 tokens
reach the corpus, about one record in ten and a third of the English text that
extraction produced.

<a id="dedup-results" name="dedup-results"></a>

```python
%%tab pytorch
def rounded(x):
    """Floats to 4 decimals, numpy values to Python, NaN to None."""
    if isinstance(x, dict):
        return {str(k): rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rounded(v) for v in x]
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        x = x.item()
    if isinstance(x, float):
        return None if x != x else round(x, 4)
    return x

def loose_bad(new, old, path=()):
    """The paths of results that depend on float32 arithmetic (k-means)
    or on vector products where new and old differ by more than the
    tolerance: 2 for a count, 1e-3 for the threshold, 0.01 for a rate."""
    if isinstance(new, dict) and isinstance(old, dict):
        keys = set(new) | set(old)
        return [p for k in sorted(keys, key=str) for p in (loose_bad(
            new.get(k), old.get(k), path + (k,)) if k in new and k in old
            else [path + (k,)])]
    if isinstance(new, list) and isinstance(old, list):
        if len(new) != len(old):
            return [path]
        return [p for i, (u, v) in enumerate(zip(new, old))
                for p in loose_bad(u, v, path + (i,))]
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if num(new) and num(old):
        tol = (2 if isinstance(new, int) and isinstance(old, int) else
               1e-3 if path[-1] == 'thr' else 0.01)
        return [] if abs(new - old) <= tol else [path]
    return [] if new == old else [path]

LOOSE = ('semantic', 'decontam_emb')  # compared with loose_bad
RES_KEY, RES_FILE = ARTIFACTS['dedup-results']
if PLANTS_PENDING:
    say('a dedup-plants run: the results are written by the next run')
elif 'dedup-results' in RERUN:
    blob = json.dumps(rounded(R), sort_keys=True, indent=1).encode('utf-8')
    d2l.lm_save_rerun(RES_FILE, lambda f: pathlib.Path(f).write_bytes(blob))
elif RERUN and RES_KEY not in d2l.DATA_HUB:
    say(f'{RES_KEY} is not registered yet: nothing to compare with')
else:
    reg = json.load(open(d2l.lm_artifact(RES_KEY)))
    live = rounded(R)
    strict = lambda x: {k: v for k, v in x.items() if k not in LOOSE}
    a = d2l.json_agreement(strict(live), strict(reg))
    bad = a['mismatches'] + a['missing']
    loose = loose_bad({k: live.get(k) for k in LOOSE},
                      {k: reg.get(k) for k in LOOSE})
    say(f'against {RES_KEY}: {a["equal"]}/{a["values"]} values equal, '
        f'largest numeric difference {a["max_diff"]:.2g}; '
        f'{", ".join(LOOSE)} within tolerance: {not loose}')
    for k in (bad + loose)[:20]:
        say('  differs or one-sided:', '/'.join(map(str, k)))
    assert not bad and not loose and a['max_diff'] <= 1e-9
# the kernel's own peak; each of the N_WORKERS spawned workers adds its
# own (a fresh Python that imports d2l), not visible in this number
MEM['peak_rss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
say('wall clock (s): ' + ', '.join(f'{k} {v:.0f}' for k, v in TIMES.items()))
say(f'memory: shingle sets {MEM["shingle_sets"] / 2**30:.2f} GiB; peak '
    f'RSS of this process {MEM["peak_rss"] / 2**30:.1f} GiB, plus up to '
    f'{N_WORKERS} workers')
```

Deduplication decides that each text is seen once. It does not decide which
texts deserve to be seen more than once, or how much of a corpus should be
code, mathematics or prose. Those are questions about proportions, and
[Section 20.4](#sec_lm_data_mixtures) answers them with training runs.

### Summary <a id="summary-3" name="summary-3"></a>

Repeated text wastes compute and raises memorization, repeated test items
inflate scores, and most repeats on the web are near copies that exact hashes
miss. MinHash gives every document a signature of $k$ numbers whose positions
agree with probability equal to the Jaccard similarity of the two shingle
sets, an unbiased estimate with variance $J(1 - J)/k$, and banding turns
signatures into hash-table lookups that make a pair a candidate with
probability $1 - (1 - s^r)^b$. On 12,000 labelled pairs the measured candidate
rates follow this S-curve for 13 settings and three hash seeds, and the best
split of 128 positions, $(11, 11)$ with test F1 0.87, differs from the
uniform-weight optimum only because the pairs' similarities are not uniform.
Suffix arrays find repeated spans inside different documents, and embeddings
find rewordings and, at loose thresholds, pages that merely share a topic. A
13-gram index finds every verbatim and reformatted test item planted in
FineWeb pages and almost no paraphrase. An embedding detector finds about half
of the copies and two in five paraphrases, limited by the host text around
short items. On our crawl the three stages remove 1.7% of the documents and
leave a manifest whose hash does not depend on the number of workers.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_lm_dedup-containment" name="ex_lm_dedup-containment"></a>**Containment.** A document has 100 five-gram shingles, all of which
   occur in a document of 1,000 shingles.
    1. Compute $J$ and the containment of the smaller in the larger. Will
       MinHash at $\tau = 0.8$ make the pair a candidate?
    1. Show that the containment can be computed from $J$ and the sizes
       $|A|$ and $|B|$. Why is an estimate of $C$ from $\hat J$ noisy when
       $J$ is small, and why would banding not find the pair anyway?
    1. Should a deduplicator remove the shorter document? Give one case in
       which it should and one in which it should not.

1. <a id="ex_lm_dedup-short-salted" name="ex_lm_dedup-short-salted"></a>[code] **Short documents and salted hashes.**
    1. Show that `minhash_signature(shingles(t))` is `None` for every text
       with fewer than five words, and that `lsh_candidates` never pairs such
       a document. What should a pipeline do with such documents instead?
    1. Replace blake2b by Python's built-in `hash` in a copy of the
       signature function and compute the fixture's signatures in two
       separate processes. Name two places in this section's pipeline where
       the result would break something.

1. <a id="ex_lm_dedup-bulk" name="ex_lm_dedup-bulk"></a>**Candidates from the bulk.** A corpus of $N$ documents has a share
   $\phi$ of its pairs at similarity $s$ and the rest at similarity 0.
    1. For $s \lt  \tau$, derive the expected number of false-positive
       candidates under $b$ bands of $r$ rows.
    1. Show that $P(s) \leq b s^r$ by the union bound over bands, and that
       the bound is tight when $b s^r \ll 1$. Use it to evaluate the expected
       count for $N = 10^8$, $\phi = 10^{-4}$, $s = 0.3$ and $(b, r) =
       (14, 8)$.
    1. Keeping $b$ fixed, by what factor does lowering $r$ by one multiply
       this count? Why is that factor large where the count matters most?

1. <a id="ex_lm_dedup-limits" name="ex_lm_dedup-limits"></a>**Limits of the S-curve.**
    1. Write $P(s)$ for $r = 1$ and for $b = 1$, and explain in words what
       each extreme does.
    1. Among the splits of 128 positions with $b$ a power of two, which has
       $(1/b)^{1/r}$ closest to 0.8? Compare its exact steepest point with
       that of $(9, 13)$ and say which approximation is worse, and why.

1. <a id="ex_lm_dedup-shingle-size" name="ex_lm_dedup-shingle-size"></a>**Shingle size.**
    1. A copy replaces a share $q$ of the words of a document at random.
       Derive the approximate $J$ of the pair under $n$-word shingles, and
       find the largest $q$ at which the pair is still a duplicate at
       $\tau = 0.8$ for $n = 3$, 5 and 8.
    1. [code] Before measuring, predict how the test F1 of the best $(b, r)$
       changes with $n$. Then rebuild the labelled pairs' labels and
       decisions for $n$ from 3 to 8 and plot F1 against $n$. Is the change
       a property of the sketch or of the labels?

1. <a id="ex_lm_dedup-budget" name="ex_lm_dedup-budget"></a>[code] **The signature budget.** For $k \in \\{64, 128, 256\\}$, predict,
   then measure, the setting chosen on the training pairs, its test F1, and
   the number of candidate pairs it produces on c1. Report each F1 difference
   with a bootstrap over base documents. Is doubling $k$ worth its cost in
   memory and hashing time at $\tau = 0.8$?

1. <a id="ex_lm_dedup-numbers" name="ex_lm_dedup-numbers"></a>[code] **Changed numbers.** Make a fourth form of the 100 planted GSM8K
   problems that needs no model: replace every number by a different number
   of the same magnitude, and keep the wording. Before running, predict the
   recall of the 13-gram index and of the embedding detector on this form.
   Measure both with intervals, and explain the 13-gram result from the
   number of words between the numbers of a typical problem.

1. <a id="ex_lm_dedup-snapshots" name="ex_lm_dedup-snapshots"></a>[extended] **Two snapshots.** Extract documents from the same byte range
   of the archive files of two Common Crawl dumps a year apart, with the
   pipeline of [Section 20.1](#sec_lm_crawl) and [Section 20.2](#sec_lm_quality_filtering).
   Deduplicate each dump on its own and both together, and compare the
   retained tokens, the near-duplicate rate within and across dumps, and the
   edu scores of the documents that global deduplication removes from the
   older dump. Does your result agree with FineWeb's argument for per-dump
   deduplication?

## Data Mixtures <a id="sec_lm_data_mixtures" name="sec_lm_data_mixtures"></a>

<!-- For maintainers. Plan: docs/llm/language_models_part_plan.md, "3.4 Data
Mixtures"; blueprint docs/llm/blueprints/ch03_data.md, section 3.4. Rights:
the code pool (CodeParrot files under per-file licences) is built locally and
never hosted; only its meta and per-file attribution are registered. Every
prose sentence that quotes a T1 number says "at T1 scale" or names T1, and
its paragraph carries the mark "campaign: lm-mix-runs-t2-v1", so the step
that registers the T2 run set finds and rewrites it. -->

The previous three sections decided which documents to keep. A model is not
trained on a set of documents, though, but on a stream of them, and someone
has to decide how often each kind of text appears in that stream. Suppose we
want the model of the next chapter to write prose, Python and the occasional
proof. How much of its training budget should go to web pages, how much to
code and how much to mathematics? Released models state their answers to the
percent. By its dataset card, the pretraining mixture of Olmo 3 is 76% web
text, 14% scientific PDFs, 7% code and 2.6% mathematical web pages
(OLMo3, 2025). Nobody derives such numbers. They are hyperparameters,
like a learning rate, with one difference that makes them expensive: every
candidate needs a pretraining run of its own.

The way out is the one [Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws) took for model size and
data: study small models and hope that they predict large ones. RegMix (Liu
and colleagues, 2024) and the data mixing laws of Ye and colleagues (2024)
make the hope into a method. Train many small *proxy* models on randomly
chosen mixtures, fit a function from the mixture weights to the loss on each
domain, and minimize that function. Two worries come with the method. A
mixture that looks best after a short run might be overtaken later, its loss
curve crossing that of another; and a mixture that suits a model of five
million parameters might not suit one a hundred times larger. This section
builds the method for three domains, web text, Python and mathematics. It
measures the noise that any fitted function has to beat and compares the
mixture it selects with uniform weights and with the weights of DoReMi, a
method that optimizes a different objective. The first worry is put to the
training runs, the second to a model four times larger. Temperature sampling across languages,
the value of repeated data and annealing at the end of training come along
the way, because each changes how a mixture should be read.

<a id="data-mixtures-imports" name="data-mixtures-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="data-mixtures-extras" name="data-mixtures-extras"></a>

```python
%%tab pytorch
import collections
import gzip
import hashlib
import itertools
import json
import os
import pathlib
import shutil
import subprocess
import sys
import textwrap
import time
import pandas as pd
import yaml
from scipy import optimize, spatial, stats
```

Everything here is computed for three domains, `web`, `code` and `math`, and
judged against two target distributions over them that are fixed in
`MIX_TARGETS` before any run. `t_avg` weighs the domains equally. `t_dep`,
$(0.7, 0.15, 0.15)$, stands for a deployment that reads mostly web text with
some code and mathematics. It is an illustration, fixed in advance because a
target chosen after the results can make almost any mixture look best. One
launcher, `tools/run_mix_campaign.py`, makes all training runs of the section
and stores them in a registered run set. A normal build reads that file and
needs a GPU only for a short live check. Setting `D2L_RERUN=mix-t1` retrains all 65 runs on the
GPUs named in `CUDA_VISIBLE_DEVICES`, which takes about twenty minutes on
four RTX 4090s, and writes the result under a new name.

<a id="data-mixtures-config" name="data-mixtures-config"></a>

```python
%%tab pytorch
#@save
MIX_DOMAINS = ('web', 'code', 'math')

#@save
MIX_TARGETS = {  # target weights over MIX_DOMAINS, fixed before any run
    't_avg': (1 / 3, 1 / 3, 1 / 3), 't_dep': (0.7, 0.15, 0.15)}

def say(*args, sep=' '):
    """print, each line wrapped to the page's 100 columns."""
    print('\n'.join(l if len(l) <= 100 else textwrap.fill(
        l, 100, subsequent_indent='    ', break_long_words=False,
        break_on_hyphens=False) for l in sep.join(map(str, args)).split('\n')))

DOMAINS = MIX_DOMAINS
T_AVG, T_DEP = (np.array(MIX_TARGETS[k]) for k in ('t_avg', 't_dep'))
ARTIFACTS = {'mix-t1': ('lm-mix-runs-t1-v2', 'lm-mix-runs-t1-v2.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
GPU = torch.cuda.is_available()
assert GPU or not RERUN, 'the mix-t1 regeneration trains on a GPU'
# The T2 campaign's logs replace the T1 run set once they are registered
T2 = 'lm-mix-runs-t2-v1' in d2l.DATA_HUB and not RERUN
RUNS_KEY = 'lm-mix-runs-t2-v1' if T2 else 'lm-mix-runs-t1-v2'
CONFIG = 't2' if T2 else 't1'
TAG = f'[at {CONFIG.upper()} scale]'
say(f'configuration {CONFIG}' + ('' if T2 else ' (the T2 campaign logs are '
    'not yet committed)'), '| regenerating:', ', '.join(sorted(RERUN))
    or 'none')
```

<a id="data-mixtures-data-hub" name="data-mixtures-data-hub"></a>

```python
%%tab pytorch
#@save
d2l.DATA_HUB['lm-mix-web-20m-v1'] = (  # 20M reference-tokenizer tokens of
    # FineWeb-Edu's side buckets 1-7 (20.4); ODC-By
    d2l.LM_DATA_URL + 'lm-mix-web-20m-v1.tar',
    '02e073e66edbf4a7a83fa0936e4222a1ce3eab2f')
d2l.DATA_HUB['lm-mix-math-20m-v1'] = (  # 20M tokens of FineMath 4+ (20.4);
    # ODC-By
    d2l.LM_DATA_URL + 'lm-mix-math-20m-v1.tar',
    'aa1d5bf776548da1610d06148d339b33a57eb026')
d2l.DATA_HUB['lm-mix-val-1m-v1'] = (  # the web and mathematics validation
    # sets, 1M tokens each (20.4); ODC-By
    d2l.LM_DATA_URL + 'lm-mix-val-1m-v1.tar',
    '3b3aeb6a0b35c756b15d7fe05ea6a22ded3efd74')
d2l.DATA_HUB['lm-mix-code-meta-v1'] = (  # the code pool's meta and per-file
    # attribution, no code: CodeParrot's files are built locally (20.4)
    d2l.LM_DATA_URL + 'lm-mix-code-meta-v1.tar',
    '15ad995f32fb085771f2be54c5fd65b392c974c7')
d2l.DATA_HUB['lm-mix-web-150m-v1'] = (  # the T2 pools: 150M tokens of
    # FineWeb-Edu's side buckets 1-7 (20.4); ODC-By
    d2l.LM_DATA_URL + 'lm-mix-web-150m-v1.tar',
    'e38535606a46743f4d255d90cfab169f6f186297')
d2l.DATA_HUB['lm-mix-math-150m-v1'] = (  # 150M tokens of FineMath 4+
    # (20.4); ODC-By
    d2l.LM_DATA_URL + 'lm-mix-math-150m-v1.tar',
    '0b55675617bbd88e8cea96b99947e62a5ca76ddf')
d2l.DATA_HUB['lm-mix-val-2m-v1'] = (  # the T2 web and mathematics
    # validation sets, 2M tokens each (20.4); ODC-By
    d2l.LM_DATA_URL + 'lm-mix-val-2m-v1.tar',
    'dc2deae77f8ebc37a599d04c46b97ae229961edb')
d2l.DATA_HUB['lm-mix-code150-meta-v1'] = (  # the T2 code pool's meta and
    # attribution, no code (20.4)
    d2l.LM_DATA_URL + 'lm-mix-code150-meta-v1.tar',
    '139d6b2a3d463867cab48cd0b64986d7c0466996')
d2l.DATA_HUB['lm-mix-runs-t1-v1'] = (  # the 41 T1 runs, the selection,
    # DoReMi's weights and the T2 smoke (mix-t1 regeneration, 20.4)
    d2l.LM_DATA_URL + 'lm-mix-runs-t1-v1.json',
    '92abf76a5e9891ba3efe5c5daa5f2a021f05c9e4')
d2l.DATA_HUB['lm-mix-runs-t1-v2'] = (  # v1's runs without the staged arm,
    # plus the 27 runs of the v2 design (20.4)
    d2l.LM_DATA_URL + 'lm-mix-runs-t1-v2.json',
    '8b44a65a466ac5a938dcbe58eef6a89a130a7249')
d2l.DATA_HUB['lm-mix-runs-t2s-v1'] = (  # a small-scale test of the T2 code
    # path on four RTX 4090s: the T2 design at half its tokens (20.4)
    d2l.LM_DATA_URL + 'lm-mix-runs-t2s-v1.json',
    'dac131e52de0e8b0d8ae883f5005eee6c3dcf60d')

# lm-mix-runs-t2-v1 is added after the T2 campaign
MIX_KEYS = ('lm-mix-web-20m-v1', 'lm-mix-math-20m-v1', 'lm-mix-val-1m-v1',
            'lm-mix-code-meta-v1', 'lm-mix-runs-t1-v1', 'lm-mix-runs-t1-v2',
            'lm-mix-web-150m-v1',
            'lm-mix-math-150m-v1', 'lm-mix-val-2m-v1',
            'lm-mix-code150-meta-v1', 'lm-mix-runs-t2s-v1',
            'lm-mix-runs-t2-v1')
UPSTREAM = ('lm-r2-tokenizer-v1',)
for name, keys in (('this section', MIX_KEYS), ('upstream', UPSTREAM)):
    say(f'{name}: registered', ', '.join(
        k for k in keys if k in d2l.DATA_HUB) or 'none', '| pending:',
        ', '.join(k for k in keys if k not in d2l.DATA_HUB) or 'none')
```

### Mixture Weights as Hyperparameters <a id="subsec_lm_mix_weights" name="subsec_lm_mix_weights"></a>

A *mixture* over $m$ domains is a vector of weights $\mathbf{w}$ on the
simplex, $w\_i \geq 0$ and $\sum\_i w\_i = 1$. Each training sequence is drawn
from domain $i$ with probability $w\_i$; our sampler allocates the sequences so
that every domain stays within one sequence of its share at every step, which
removes the sampling noise of the shares themselves. Write $b\_i(\mathbf{w})$
for the loss on held-out text of domain $i$ of a model trained on mixture
$\mathbf{w}$. We will judge mixtures by two objectives: the average
$\frac{1}{m}\sum\_i b\_i(\mathbf{w})$, which is the target-weighted loss
$\sum\_i t\_i b\_i(\mathbf{w})$ with $\mathbf{t}$ set to `t_avg`, and the same
sum with $\mathbf{t}$ set to `t_dep`.

The losses must be comparable across domains, and losses per token are not.
A token of web prose stands for about 4.5 bytes of text under our tokenizer
and a token of Python for about 2.4, so a model can have a lower loss per
token on code and still predict code worse. We therefore report *bits per
byte*, as in [Likelihood of Running Text](24_chapter_lm-01-pretrained.md#subsec_lm_bpb): the summed negative
log-likelihood in nats, divided by $\ln 2$ times the number of UTF-8 bytes
the scored tokens stand for (`bpb_from_nll`). Bits per byte do not depend on
the tokenizer, so a gain measured in them is a gain in prediction and not in
segmentation. To credit a difference in loss to the mixture, everything else
must be held fixed: the tokenizer, the model, the number of training tokens,
the learning-rate schedule and its peak, the evaluation sets and the seed
that orders the data.

The study comes in two tiers of the same code, fixed in `MIX_CONFIGS` before
any run. T1 trains proxies of 4.6 million parameters for $2^{24}$ tokens per
run and fits on one consumer GPU. T2 trains proxies of 20.3 million
parameters for $2^{27}$ tokens per run, eight times the tokens on a model four
times larger, and is packaged as a campaign for a larger machine. Every
number quoted in the text comes from the T1 runs, and each such sentence
says so. A test of the T2 design at half its tokens, run on four RTX
4090s, appears only in [Transfer Across Scale](#subsec_lm_mix_transfer), as a first look at
a larger proxy. The full T2 campaign has not been run.
<!-- campaign: lm-mix-runs-t2-v1 -->

<a id="data-mixtures-configs" name="data-mixtures-configs"></a>

```python
%%tab pytorch
#@save
ProxyCfg = collections.namedtuple('ProxyCfg', (
    'num_hiddens num_heads num_blks seq_len batch micro_batch lr '
    'warmup_frac schedule decay_frac final_lr_frac weight_decay betas dtype '
    'vocab_size'), defaults=(1024, 64, 16, 1e-3, 0.02, 'cosine', 0.2, 0.1,
                             0.1, (0.9, 0.95), 'bfloat16', 32768))

#@save
MIX_EDGES = (  # seed-free training mixtures near the corners of the simplex
    (0.8, 0.1, 0.1), (0.1, 0.8, 0.1), (0.1, 0.1, 0.8))

#@save
MIX_CONFIGS = {  # the study's two tiers, fixed before any run
    't1': dict(  # one RTX 4090
        name='t1', domains=MIX_DOMAINS, targets=MIX_TARGETS, target='t_dep',
        proxy=ProxyCfg(num_hiddens=128, num_heads=2, num_blks=2),
        tokens=2**24, pool='20m', val='1m', pool_tokens=20_000_000,
        val_tokens=1_000_000, keys={
            'web-20m': 'lm-mix-web-20m-v1', 'math-20m': 'lm-mix-math-20m-v1',
            'web-val-1m': 'lm-mix-val-1m-v1',
            'math-val-1m': 'lm-mix-val-1m-v1'},
        code_meta='lm-mix-code-meta-v1', runs_key='lm-mix-runs-t1-v2',
        train=((1.0, 6), (0.3, 6)), edges=MIX_EDGES, held=4,
        design_seeds=(0, 1), cos_seeds=(1, 2, 3, 4), arm_seeds=(0, 1, 2),
        max_weight=0.9, lr_grid=(5e-4, 1e-3, 2e-3, 4e-3), lr_tokens=2**23,
        lr_tie=1e-3, eval_at=tuple(k / 8 for k in range(1, 9)),
        arm_eval_at=tuple(k / 20 for k in range(1, 21)), curve_windows=256,
        log_every=10, ckpt_every=256, stage_frac=0.8, select='mixlaw',
        compile=False, doremi=dict(eta=1.0, smooth=1e-3),
        pure_seeds=(1, 2),  # added in v2, with the three entries below
        lr_check=dict(lr=1e-3, seeds=(0, 1, 2), mixtures={
            'web': (1.0, 0.0, 0.0), 'edge': MIX_EDGES[0],
            'uniform': (1 / 3, 1 / 3, 1 / 3)}),
        anneal=dict(weights=MIX_EDGES[2], recency_frac=0.9),
        horizon=dict(factor=4, seeds=(0, 1), max_epochs=2)),
    't2': dict(  # the campaign package: run on a faster node
        name='t2', domains=MIX_DOMAINS, targets=MIX_TARGETS, target='t_dep',
        proxy=ProxyCfg(num_hiddens=320, num_heads=5, num_blks=8),
        tokens=2**27, pool='150m', val='2m', pool_tokens=150_000_000,
        val_tokens=2_000_000, keys={
            'web-150m': 'lm-mix-web-150m-v1',
            'math-150m': 'lm-mix-math-150m-v1',
            'web-val-2m': 'lm-mix-val-2m-v1',
            'math-val-2m': 'lm-mix-val-2m-v1'},
        code_meta='lm-mix-code150-meta-v1', runs_key='lm-mix-runs-t2-v1',
        train=((1.0, 8), (0.3, 8)), edges=MIX_EDGES, held=8,
        design_seeds=(0, 1), cos_seeds=(1, 2), arm_seeds=(0, 1, 2),
        max_weight=0.9, lr_grid=(5e-4, 1e-3, 2e-3, 4e-3), lr_tokens=2**25,
        lr_tie=1e-3, eval_at=tuple(k / 8 for k in range(1, 9)),
        arm_eval_at=tuple(k / 20 for k in range(1, 21)), curve_windows=256,
        log_every=10, ckpt_every=256, stage_frac=0.8, select='mixlaw',
        compile=True, doremi=dict(eta=1.0, smooth=1e-3))}
```

The web domain is FineWeb-Edu as released, the corpus whose recipe
[Section 20.2](#sec_lm_quality_filtering) rebuilt. Its filter is the released
classifier, trained on the labels of Llama-3-70B and cut at a rounded score of
3, which keeps about twice as much text as the cut on Qwen3.8-27B's stricter
scale in that section. The chapter splits
it into 256 buckets by a hash of each document's id, so the bucket of a
document depends on nothing but its id, and every section that uses the
corpus agrees on which document lies where.

<a id="data-mixtures-bucket-def" name="data-mixtures-bucket-def"></a>

```python
%%tab pytorch
#@save
def fwedu_bucket(doc_id):
    """The bucket (0-255) of a FineWeb-Edu document: the first 32 bits of
    the SHA-256 of its id string (as released, <urn:uuid:...>) mod 256."""
    return int(hashlib.sha256(doc_id.encode('utf-8')).hexdigest()[:8],
               16) % 256

#@save
FWEDU_BUCKETS = {  # bucket ranges of the chapter's FineWeb-Edu splits
    'val': range(0, 1),         # the reference model's validation set
    'side': range(1, 8),        # side pool: 20.4's and 20.5's web training text
    'side_val': range(8, 9),    # side validation
    'train': range(9, 256)}     # the reference model's training shards
```

The three pools follow. Web text comes from buckets 1 to 7, with bucket 8 as
its validation set. Code is Python from CodeParrot's cleaned GitHub files,
kept only where a file's own licence is permissive (MIT, Apache 2.0, BSD or
ISC). These files carry individual licences, so the book hosts only their
metadata and per-file attribution, and `tools/build_mix_pools.py` builds the
pool on the reader's machine. Mathematics is FineMath at its highest quality
level (4 and above), web pages about mathematics selected by a classifier
much like that of [Section 20.2](#sec_lm_quality_filtering). Every pool is
tokenized with the reference tokenizer that [Section 20.6](#sec_lm_tokenizers)
trains, and every pool holds at least one run's full budget of tokens, so
even a run on a single domain reads each token once. Code is split into pool
and validation by repository and path, FineWeb-Edu by document id, so forks
and near-duplicates can land on both sides of the split; CodeParrot is
deduplicated exactly but not fuzzily. At the model sizes of this section and
a single epoch the effect is too small to matter, but a production pipeline
would split after the near-duplicate stage of [Section 20.3](#sec_lm_dedup).

<a id="data-mixtures-pools" name="data-mixtures-pools"></a>

```python
%%tab pytorch
C = d2l.MIX_CONFIGS[CONFIG]
POOLS, VALS = d2l.mix_pools(C)
for c in d2l.MIX_CONFIGS.values():  # a pure-domain run reads all its tokens
    assert c['pool_tokens'] >= c['tokens']
meta = {d: (POOLS[d].meta, VALS[d].meta) for d in POOLS if d in VALS}
if 'code' not in meta:  # CodeParrot's files are not hosted (their licences)
    say('code pool not built here: python tools/build_mix_pools.py '
        f'--config {CONFIG}; its meta comes from {C["code_meta"]}')
    tar = d2l.download_keyed(C['code_meta'])
    root = pathlib.Path(tar).with_suffix('')
    if not (root / 'meta.json').exists():
        root.mkdir(exist_ok=True)
        d2l.extract(tar, str(root))
    with open(root / 'meta.json') as f:
        m = json.load(f)
    meta['code'] = (m[f'code-{C["pool"]}.bin'], m[f'code-val-{C["val"]}.bin'])
POOL_TABLE = pd.DataFrame([dict(
    domain=d, split=split, tokens=m['n_tokens'], documents=m['n_docs'],
    bytes_per_token=m['n_bytes_scored'] / m['n_tokens'],
    tokenizer=m['tokenizer_sha256'][:12], here=d in POOLS)
    for d in DOMAINS for split, m in zip(('pool', 'val'), meta[d])])
say(POOL_TABLE.round(3).to_string(index=False))
assert POOL_TABLE.tokenizer.nunique() == 1, 'pools from different tokenizers'
assert (POOL_TABLE[POOL_TABLE.split == 'pool'].tokens >= C['tokens']).all()
for d, P in itertools.chain(POOLS.items(), VALS.items()):  # one EOS per doc
    eos = P.meta['eos_id']
    assert int((np.asarray(P.ids) == eos).sum()) == P.meta['n_docs'], d
for P, side in ((POOLS['web'], 'side'), (VALS['web'], 'side_val')):
    docs = pathlib.Path(P.ids.filename).with_suffix('.docs.jsonl.gz')
    with gzip.open(docs, 'rt') as f:
        ids = [json.loads(row)['doc_id'] for row in itertools.islice(f, 1000)]
    assert all(d2l.fwedu_bucket(i) in d2l.FWEDU_BUCKETS[side] for i in ids)
say('bucket rule: the first 1,000 web documents of the pool lie in '
    'buckets 1-7, those of the validation set (up to 1,000) in bucket 8')
```

Bytes per token differ by almost a factor of two between web text and code,
which is why the losses below are always per byte. The pools also differ in
documents: 20 million tokens are about 19,000 web pages, 12,000 mathematics
pages or 4,800 Python files, so the same weight yields very different numbers
of distinct documents in each domain.

#### Temperature Sampling and Repetition <a id="subsec_lm_mix_temperature" name="subsec_lm_mix_temperature"></a>

Before training anything, it is worth asking what a mixture costs in data.
When the sources differ greatly in size, as languages do, sampling in
proportion to size starves the small ones, and sampling uniformly reads the
small ones over and over. *Temperature sampling* interpolates between the
two. Source $i$ with $n\_i$ documents (or tokens) is sampled with probability

$$
p\_i = \frac{n\_i^{\alpha}}{\sum\_j n\_j^{\alpha}},
\qquad
e\_i = \frac{p\_i D}{n\_i} = \frac{D\\, n\_i^{\alpha - 1}}{\sum\_j n\_j^{\alpha}},
$$

<p align="right">(20.4.1)</p>

<a id="eq_lm_mix_epochs" name="eq_lm_mix_epochs"></a>

where $D$ is the number drawn in all and $e\_i$ the number of epochs of source
$i$. At $\alpha = 1$ the sampling is proportional and every source is read
equally often, $e\_i = D / \sum\_j n\_j$. At $\alpha = 0$ it is uniform. For any
$\alpha \lt  1$ the factor $n\_i^{\alpha - 1}$ decreases with $n\_i$, so the
smallest sources are repeated most. Multilingual BERT sampled languages with
$\alpha = 0.7$, and XLM-R and mT5 with $\alpha = 0.3$.

Repeated tokens are worth less than fresh ones. Muennighoff and colleagues trained models on data
repeated for many epochs and found that up to about four epochs
of repetition change the loss little compared with fresh data, while beyond
that the value of each further pass decays
(Muennighoff et al., 2023). They summarized the effect in an
*effective* number of tokens. For $U$ unique tokens read for $E$ epochs, with
$R = E - 1$ repetitions,

$$
D' = U + U R^\ast \bigl(1 - e^{-R/R^\ast}\bigr),
$$

<p align="right">(20.4.2)</p>

<a id="eq_lm_mix_effective" name="eq_lm_mix_effective"></a>

with a fitted constant $R^\ast \approx 15.4$. For small $R$ the exponential is
close to $1 - R/R^\ast$ and $D' \approx U(1 + R) = UE$: repeats count as fresh
tokens. For $R \gg R^\ast$ the value saturates at $U(1 + R^\ast)$, and further
epochs add nothing. The form is the integral of $dD'/dR = U e^{-R/R^\ast}$, an
assumption that each repeat is worth a little less than the previous one; the
paper fits it, it does not derive it. Three short functions implement these
formulas and the sampler of random mixtures that the proxy runs will need.

<a id="data-mixtures-mix-defs" name="data-mixtures-mix-defs"></a>

```python
%%tab pytorch
#@save
def temperature_weights(sizes, alpha):
    """Sampling probabilities p_i proportional to n_i ** alpha: alpha = 1
    samples in proportion to size, alpha = 0 uniformly. sizes is a dict or
    a sequence; the result has the same form."""
    n = np.array(list(sizes.values()) if isinstance(sizes, dict) else sizes,
                 dtype=float)
    p = np.exp(alpha * np.log(n) - (alpha * np.log(n)).max())
    p = p / p.sum()
    return dict(zip(sizes, p)) if isinstance(sizes, dict) else p

#@save
def effective_tokens(unique, epochs, r_star=15.4):
    """Effective data D' = U + U R* (1 - exp(-R / R*)) of `epochs` passes
    over `unique` tokens (R = epochs - 1 repeats): the data-constrained law
    of Muennighoff et al. with their fitted R*. Less than one epoch counts
    what was read."""
    E = np.asarray(epochs, dtype=float)
    R = np.maximum(E - 1, 0)
    return unique * np.minimum(E, 1) + unique * r_star * (1 - np.exp(
        -R / r_star))

#@save
def sample_mixtures(n, domains, concentration, seed, max_weight=0.9,
                    min_weight=0.0):
    """n mixtures over the domains, (n, m), drawn from the symmetric
    Dirichlet(concentration) and kept only when every weight lies in
    [min_weight, max_weight] (rejection), in the order drawn."""
    rng, m, out = np.random.default_rng(seed), len(domains), []
    while len(out) < n:
        w = rng.dirichlet(np.full(m, concentration))
        if min_weight <= w.min() and w.max() <= max_weight:
            out.append(w)
    return np.array(out)
```

The first check uses three toy sources of 1,000, 100 and 10 documents, where
[Eq. 20.4.1](#eq_lm_mix_epochs) can be compared with a simulated sampler. Then we
apply the formula to ten real languages: the nine FineWeb-2 languages that
[Section 20.6](#sec_lm_tokenizers) uses, with document counts read from the dataset
on 2026-10-28, and English from FineWeb, the English corpus that FineWeb-2
extends, read on 2026-11-16. The budget is $10^{10}$ documents, about a third
of all ten together.

<a id="data-mixtures-temperature" name="data-mixtures-temperature"></a>

```python
%%tab pytorch
n_toy, D_toy = np.array([1000, 100, 10]), 100_000  # D1 on three toy sources
p = d2l.temperature_weights(n_toy, 0.3)
e = p * D_toy / n_toy
counts = np.random.default_rng(0).multinomial(D_toy, p)
se = np.sqrt(D_toy * p * (1 - p)) / n_toy
assert abs(p.sum() - 1) < 1e-12 and (np.abs(counts / n_toy - e) < 3 * se).all()
assert e[2] > e[1] > e[0]
say('D1 (alpha 0.3, sizes 1000/100/10): p =', p.round(4), '| epochs',
    e.round(1), '| simulated', (counts / n_toy).round(1))
FW_ROWS = {  # documents per language (FineWeb-2 configs; English: FineWeb)
    'eng (FineWeb)': 25_886_364_489, 'rus_Cyrl': 699_118_293,
    'cmn_Hani': 636_092_280, 'deu_Latn': 496_029_661,
    'jpn_Jpan': 400_164_452, 'arb_Arab': 62_019_605,
    'kor_Hang': 60_904_429, 'tha_Thai': 35_921_239,
    'hin_Deva': 22_151_227, 'swh_Latn': 1_218_969}
D_DOCS = 10**10  # documents drawn in all
rows = {}
for alpha in (1.0, 0.7, 0.3, 0.0):
    p = d2l.temperature_weights(FW_ROWS, alpha)
    for lang, n in FW_ROWS.items():
        rows[lang, f'p (alpha {alpha:g})'] = p[lang]
        rows[lang, f'epochs (alpha {alpha:g})'] = p[lang] * D_DOCS / n
TEMP = pd.Series(rows).unstack()[[f'{k} (alpha {a:g})' for a in (
    1.0, 0.7, 0.3, 0.0) for k in ('p', 'epochs')]].loc[list(FW_ROWS)]
for k in ('p', 'epochs'):  # sampling probability, then epochs per language
    say(TEMP[[c for c in TEMP.columns if c.startswith(k + ' ')]].to_string(
        float_format=lambda v: f'{v:.3g}'))
say('read more than four times (the repeated-data limit below):',
    {c.split()[-1][:-1]: list(TEMP.index[TEMP[c] > 4])
     for c in TEMP.columns if c.startswith('epochs')})
alphas = np.linspace(0, 1, 21)
d2l.plot(alphas, [[d2l.temperature_weights(FW_ROWS, a)[lang] for a in alphas]
                  for lang in FW_ROWS], 'alpha', 'sampling probability',
         yscale='log', figsize=(5, 3.5))
legend = d2l.plt.gca().legend(list(FW_ROWS), loc='center left',
                              bbox_to_anchor=(1, 0.5))
```

The formula and the simulation agree, and the smallest toy source is read
about 1,400 times. The real languages show the same effect at scale. In
proportion to size, English takes 92% of the samples and every language is
read a third of a time. At $\alpha = 0.3$ English falls to about a third,
Swahili, with 1.2 million documents, rises from 0.004% to 1.7% of the
samples, and is read 143 times. Five of the ten languages pass four epochs
at $\alpha = 0.3$; at $\alpha = 0.7$ only Swahili does. Temperature sampling
does not create data. It decides how often the small languages are repeated,
and the next cell says what such repetition is worth.

For the effective-data law we take $U = 10^9$ unique tokens and evaluate four
epochs, the saturation, and the point at which counting repeats as fresh
tokens overstates their value by 10%.

<a id="data-mixtures-repetition" name="data-mixtures-repetition"></a>

```python
%%tab pytorch
U = 1e9
four = float(d2l.effective_tokens(U, 4)) / (4 * U)
limit = float(d2l.effective_tokens(U, 1001)) / (U * (1 + 15.4))
E_10 = optimize.brentq(lambda E: E * U / d2l.effective_tokens(U, E) - 1.1,
                       1.01, 50)
assert abs(four - 0.932) < 0.005 and abs(limit - 1) < 1e-3
say(f"D'(4 epochs) / (4U) = {four:.3f}; D'(R = 1000) / (U (1 + R*)) = "
    f'{limit:.6f}; U E overstates D\' by 10% at E = {E_10:.2f} '
    f'(R = {E_10 - 1:.2f})')
```

Four epochs keep about 93% of their nominal value, and the simple product
$UE$ is off by 10% only at about 4.8 epochs, which is why "up to four epochs
is almost free" is a fair summary of the law. The saturation is severe,
though. Swahili read 143 times is worth $U(1 + 15.4)$, about 11% of what 143
fresh copies would be, so temperature sampling at $\alpha = 0.3$ spends most
of Swahili's share on tokens that teach almost nothing. UniMax (Chung and
colleagues, 2023) draws the consequence and caps the epochs of each language
instead of choosing a temperature. In our three domains no pool is ever read
more than once, by construction, so repetition plays no part in the
experiments below; it returns in [Section 20.5](#sec_lm_synthetic_data), where
rephrasing a small source is a way to make unique tokens out of repeated
ones.

### Proxy Runs and Regression <a id="subsec_lm_mix_regmix" name="subsec_lm_mix_regmix"></a>

RegMix turns the choice of weights into a regression problem in five steps.
Draw many mixtures at random from the simplex. Train a small proxy model on
each, with everything else held fixed. Measure the loss of each proxy on each
domain. Fit a function from the weights to these losses. Minimize the fitted
target loss and train the minimizing mixture. RegMix fitted gradient-boosted
trees to 512 proxies of one million parameters, then trained a model of one
billion parameters, a thousand times larger, on the chosen mixture. Our
version is much smaller, and checks each step against the noise of the
proxies themselves.

#### The Proxy Model <a id="subsec_lm_mix_proxy" name="subsec_lm_mix_proxy"></a>

A proxy is the book's `d2l.GPT` with the reference tokenizer's vocabulary of
32,768, trained by AdamW with a warmup and a decaying learning rate as in
[Section 9.7](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler). `train_proxy_lm` takes the pools, the weights and a
token budget, and its data stream depends only on the triple (seed, weights,
tokens). The pools are cut into windows of `seq_len + 1` tokens, each domain's
windows are read in a fresh random order per epoch, and the allocation of
sequences to domains follows the weights as above. A list of `stages` switches
to other weights at given fractions of the run, which is how the annealed arm
below is trained. Losses come back as summed negative log-likelihoods and
byte counts per domain, so they convert to bits per byte with
`bpb_from_nll`, and the function refuses a budget that would read any pool
more than `max_epochs` times instead of silently repeating tokens.

<a id="data-mixtures-proxy-defs" name="data-mixtures-proxy-defs"></a>

```python
%%tab pytorch
#@save
def bpb_from_nll(sum_nll_nats, n_bytes):
    """Bits per byte from a summed negative log-likelihood in nats and the
    number of UTF-8 bytes the scored tokens stand for."""
    return float(sum_nll_nats) / (math.log(2) * n_bytes)

#@save
def train_proxy_lm(pools, weights, tokens, cfg, seed=0, eval_sets=None,
                   stages=None, log_every=50, *, max_epochs=1,
                   stop_tokens=None, eval_at=(0.25, 0.5, 0.75, 1.0),
                   curve_windows=None, byte_lengths=None, ckpt=None,
                   ckpt_every=256, resume=None, compile=False, device=None):
    """Train a proxy d2l.GPT on `tokens` tokens of the mixture `weights`
    ({domain: weight}) of token pools, switching to the weights of each
    (fraction, weights) of `stages` at that fraction of the run. Returns
    the log [step, tokens, loss, seconds], the evaluations at the
    fractions eval_at (per domain of eval_sets, on the first curve_windows
    windows), the final evaluation on all windows, the epochs each pool was
    read, throughput, parameter count and peak memory. stop_tokens ends the
    run early on the same schedule and stream; ckpt/resume save and restore
    a checkpoint every ckpt_every steps."""
    device = device or d2l.try_gpu()
    stream = d2l._ProxyStream(pools, weights, tokens, cfg.seq_len, cfg.batch,
                              seed, stages, max_epochs)
    steps, per_step = stream.steps, cfg.batch * cfg.seq_len
    stop = steps if stop_tokens is None else min(steps,
                                                 stop_tokens // per_step)
    model = d2l._proxy_model(cfg, seed).to(device)
    opt = d2l._proxy_optimizer(model, cfg)
    if eval_sets and byte_lengths is None:
        byte_lengths = d2l.token_byte_lengths(d2l.r2_tokenizer())
    evaluate = lambda n: {d: d2l._proxy_eval(model, getattr(v, 'ids', v), cfg,
                                             byte_lengths, n)
                          for d, v in (eval_sets or {}).items()}
    key = d2l._proxy_fingerprint(weights, stages, tokens, seed, cfg)
    start, out = 0, dict(log=[], evals=[], final=None, seconds=0.0)
    if resume is not None:
        start, out = d2l._proxy_load(resume, model, opt, key)
    fwd = torch.compile(model) if compile else model
    at = {max(1, round(f * steps)): f for f in eval_at}
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    seconds = seconds0 = out['seconds']
    for step in range(start, stop):
        t0 = time.perf_counter()
        for g in opt.param_groups:
            g['lr'] = cfg.lr * d2l._lr_at(step, steps, cfg)
        X = torch.from_numpy(stream.batch(step)[0]).to(device)
        loss = 0.0
        for Xm in X.split(cfg.micro_batch):  # gradient accumulation
            l = d2l._per_token_nll(fwd, Xm, cfg).mean() * len(Xm) / len(X)
            l.backward()
            loss = loss + l.detach()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if ((step + 1) % log_every == 0 or step + 1 in at or step + 1 == stop
                or ckpt and (step + 1) % ckpt_every == 0):
            loss = float(loss)  # waits for the GPU, so the clock is right
            seconds += time.perf_counter() - t0
            out['log'].append([step + 1, (step + 1) * per_step, loss,
                               round(seconds, 3)])
        else:
            seconds += time.perf_counter() - t0
        if step + 1 in at and eval_sets:
            out['evals'].append(dict(frac=at[step + 1], step=step + 1,
                                     tokens=(step + 1) * per_step,
                                     domains=evaluate(curve_windows)))
        if ckpt and ((step + 1) % ckpt_every == 0 or step + 1 == stop):
            out['seconds'] = seconds
            d2l._proxy_save(ckpt, model, opt, step + 1, out, key)
    if stop == steps and eval_sets:
        out['final'] = evaluate(None)
    out.update(steps=steps, stopped_at=stop, n_params=d2l.num_params(model),
               epochs=stream.epochs, epoch_starts=stream.epoch_starts,
               seconds=seconds, throughput=(stop - start) * per_step / max(
                   seconds - seconds0, 1e-9),
               peak_mem=(torch.cuda.max_memory_allocated(device) / 2**30
                         if device.type == 'cuda' else None))
    return out
```

Before any GPU run, four properties are checked on the CPU in 32-bit floating
point with a two-block model of width 32. The stream must be a function of
(seed, weights, tokens). The allocation must keep every domain within one
sequence of its share. A model that gives every token probability $1/32{,}768$
scores exactly 15 bits per token, so its bits per byte must be 15 divided by
the bytes per token. And the parameter counts of both tiers must match the
arithmetic of [Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws), $V d + 12 L d^2$ for vocabulary $V$,
width $d$ and $L$ blocks.

<a id="data-mixtures-proxy-checks" name="data-mixtures-proxy-checks"></a>

```python
%%tab pytorch
tiny = d2l.ProxyCfg(32, 2, 2, seq_len=64, batch=8, micro_batch=4,
                    dtype='float32')
two = {d: POOLS[d] for d in ('web', 'math')}
w2 = {'web': 0.7, 'math': 0.3}
hashes = lambda s: [hashlib.sha256(s.batch(k)[0].tobytes()).hexdigest()
                    for k in range(10)]
streams = [d2l._ProxyStream(two, w2, 2**14, 64, 8, seed) for seed in (0, 0, 1)]
assert hashes(streams[0]) == hashes(streams[1]) != hashes(streams[2])
runs = [d2l.train_proxy_lm(two, w2, 20 * 8 * 64, tiny, seed=0, log_every=1,
                           device=torch.device('cpu')) for _ in range(2)]
assert abs(runs[0]['log'][19][2] - runs[1]['log'][19][2]) <= 1e-6
s = d2l._ProxyStream(two, w2, 10**4 * 64, 64, 1, seed=0)  # 10^4 sequences
web = np.cumsum(s.dom == 0)
lag = np.abs(web - 0.7 * np.arange(1, len(web) + 1)).max()
assert lag <= 1 and abs(web[-1] - 7000) <= 3 * math.sqrt(1e4 * 0.7 * 0.3)
say(f'same (seed, weights, tokens): the same 10 batches and the same loss '
    f'at step 20 ({runs[0]["log"][19][2]:.6f}); web share after 10^4 '
    f'sequences {web[-1] / 1e4:.4f}, never more than {lag:.2f} sequences '
    'from 0.7 n')
uni = d2l._proxy_model(tiny._replace(dtype='float64')).double()
nn.init.zeros_(uni.token_emb.weight)  # tied output: every logit is 0
BYTE_LEN = d2l.token_byte_lengths(d2l.r2_tokenizer())
r = d2l._proxy_eval(uni, VALS['web'].ids, tiny, BYTE_LEN, 32,
                    torch.device('cpu'))
assert abs(r['bpb'] / (15 * r['n_tokens'] / r['n_bytes']) - 1) < 1e-9
say(f'uniform model: {r["bpb"]:.6f} bits per byte = 15 / '
    f'{r["n_bytes"] / r["n_tokens"]:.4f} bytes per token')
with torch.device('meta'):
    N = {k: d2l.num_params(d2l._proxy_model(c['proxy']))
         for k, c in d2l.MIX_CONFIGS.items()}
for k, c in d2l.MIX_CONFIGS.items():
    p = c['proxy']
    arith = p.vocab_size * p.num_hiddens + 12 * p.num_blks * p.num_hiddens**2
    assert abs(N[k] / arith - 1) < 0.005
    flop = d2l.proxy_flops(p, c['tokens'], N[k])
    say(f'{k}: {N[k]:,} parameters (arithmetic {arith:,}; embedding '
        f'{p.vocab_size * p.num_hiddens:,}); {flop:.2g} FLOP per run')
TIER = (f'{CONFIG.upper()}: {N[CONFIG] / 1e6:.1f}M-parameter proxies, '
        f'2^{round(math.log2(C["tokens"]))} tokens per run')
say('this page reads', TIER)
```

All four hold. The parameter counts say something about the proxies
themselves: nine tenths of the T1 proxy, 4.2 of its 4.6 million parameters,
is the embedding table, and its two transformer blocks hold about 400,000.
The T2 proxy is half embedding. A T1 proxy is close to a model of which token
follows which, with a little context on top, and what it prefers is evidence
about mixtures only for models that learn the same things first. We will
return to this when we ask what transfers.

#### The Run Design <a id="subsec_lm_mix_design" name="subsec_lm_mix_design"></a>

The design draws the training mixtures from two Dirichlet distributions: six
with concentration 1, uniform on the simplex, and six with concentration 0.3,
which puts most of its mass near the edges where one weight is small. Three
fixed mixtures near the corners, $(0.8, 0.1, 0.1)$ and its permutations, are
added. Without them no training mixture would put more than about two thirds
on web text, and `t_dep`'s region would be reached only by extrapolation; a
design sampled only from the interior of the simplex cannot say much about
its edges. Four held-out mixtures are drawn from Dirichlet(1) with another
seed and never used for fitting. The rest of the runs measure the noise,
the arms and two checks. There are three seeds of each pure-domain run, four
more seeds of the uniform mixture on the schedule of the training runs, and
three seeds each for the arms of [Choosing a Mixture](#subsec_lm_mix_choose) and the
annealing arms of [Annealing and Curricula](#subsec_lm_mix_anneal). The checks train three
mixtures at half the chosen learning rate and the uniform mixture on two
schedules at four times the tokens. No weight exceeds 0.9.

<a id="data-mixtures-design" name="data-mixtures-design"></a>

```python
%%tab pytorch
TRAIN_W = np.vstack([d2l.sample_mixtures(n, DOMAINS, conc,
                                         C['design_seeds'][0], C['max_weight'])
                     for conc, n in C['train']] + [np.array(C['edges'])])
HELD_W = d2l.sample_mixtures(C['held'], DOMAINS, 1.0, C['design_seeds'][1],
                             C['max_weight'])
say(TAG, f'{len(TRAIN_W)} training mixtures (Dirichlet(1), Dirichlet(0.3), '
    f'{len(C["edges"])} near the corners) and {len(HELD_W)} held-out ones '
    f'(Dirichlet(1)), weights {DOMAINS}:')
say(pd.DataFrame(np.vstack([TRAIN_W, HELD_W]), columns=DOMAINS,
                 index=[f'train {k}' for k in range(len(TRAIN_W))]
                 + [f'held {k}' for k in range(len(HELD_W))]).round(3)
    .to_string())
SPECS = d2l.mix_run_specs(C)
for arm, W in (('train', TRAIN_W), ('held', HELD_W)):  # the launcher's design
    assert np.array_equal([s['weights'] for s in SPECS if s['arm'] == arm], W)
arms = collections.Counter(s['arm'] for s in SPECS)
say(f'{len(SPECS)} runs: ' + ', '.join(f'{n} {a}' for a, n in arms.items()))
```

The two held-out draws `held 0` and `held 1` came out almost equal by chance,
both with about 5% code, so the four held-out mixtures cover three distinct
points; any rank statistic over them is a description, not a test.

One regeneration writes the whole run set. The launcher first chooses the
peak learning rate on the uniform mixture from four values at half the run's
tokens. It then trains the runs in dependency order on all visible GPUs, fits
the regression and chooses the selected mixture by code, trains DoReMi's
weights, and finally the arms that need them. The registered run set is the
second version of the design. It keeps the 38 runs of the first version that
the second still contains, unchanged, and adds the 27 runs of the extra seeds,
the annealing arms and the checks, trained afterwards with the same code on
the same cards; a launcher pointed at a directory of finished runs trains
only the missing ones. A normal build reads the registered result, and the
cell asserts that it is the design above, trained on these pools with this
tokenizer.

<a id="data-mixtures-regen" name="data-mixtures-regen"></a>

```python
%%tab pytorch
ROOT = pathlib.Path(d2l.__file__).resolve().parents[1]  # the book's repository
LAUNCHER = ROOT / 'tools' / 'run_mix_campaign.py'
if 'mix-t1' in RERUN:
    out_dir = os.path.join('..', 'data', 'lm', 'rerun', 'mix-t1')
    gpus = os.environ.get('CUDA_VISIBLE_DEVICES')  # one worker per card
    assert gpus, 'name the cards of the regeneration in CUDA_VISIBLE_DEVICES'
    t0 = time.time()
    subprocess.run([sys.executable, str(LAUNCHER), '--config', 't1', '--gpus',
                    gpus, '--out', out_dir, '--smoke-t2'], check=True)
    say(f'mix-t1: {(time.time() - t0) / 60:.1f} min wall clock')
    d2l.lm_save_rerun(ARTIFACTS['mix-t1'][1], lambda p: shutil.copy(
        os.path.join(out_dir, C['runs_key'] + '.json'), p))
RUNS_PATH = d2l.lm_artifact(RUNS_KEY, ARTIFACTS['mix-t1'][1]
                            if 'mix-t1' in RERUN else None)
with open(RUNS_PATH) as f:
    RUNS = json.load(f)
REC = {r['run_id']: r for r in RUNS['runs']}
# The run set is the design MIX_CONFIGS fixes, trained on these pools
assert RUNS['config'] == CONFIG and RUNS['tokens'] == C['tokens']
assert RUNS['mix_config'] == json.loads(json.dumps(C))
assert [r['run_id'] for r in RUNS['runs']] == [s['run_id'] for s in SPECS]
for s in SPECS:
    if s['weights'] is not None:
        assert REC[s['run_id']]['weights'] == s['weights'], s['run_id']
for d in DOMAINS:  # a local build must not stand in for the registered pool
    for here, ran in zip(meta[d], (RUNS['pools'][d], RUNS['val'][d])):
        assert here['sha256'] == ran['sha256'], f'{d}: not the runs\' pool'
        assert (here['tokenizer_sha256'] == ran['tokenizer_sha256']
                == d2l.R2_TOKENIZER_SHA256)
SEL, DOREMI_W = RUNS['selection'], RUNS['doremi']['weights']
assert (SEL['kind'], SEL['target']) == (C['select'], C['target'])
for s in C['arm_seeds']:  # the arms trained the selection and DoReMi's weights
    assert REC[f'regsel-s{s}']['weights'] == SEL['weights']
    assert REC[f'doremi-s{s}']['weights'] == DOREMI_W
    if f'staged-s{s}' in REC:  # a design without the anneal entry
        assert REC[f'staged-s{s}']['stages'] == [[C['stage_frac'],
                                                   SEL['weights']]]
for s in SPECS:  # fixed stages, rates and horizons as designed
    for k in ('stages', 'lr', 'tokens', 'max_epochs'):
        if s.get(k) is not None:
            assert REC[s['run_id']][k] == s[k], (s['run_id'], k)
say(TAG, f'{len(REC)} runs from {os.path.basename(RUNS_PATH)}; peak '
    f'learning rate {RUNS["lr_choice"]["chosen"]:g} (chosen on the uniform '
    'mixture: ' + ', '.join(f'{lr} -> {v:.4f} bpb' for lr, v in
                             RUNS['lr_choice']['mean_bpb'].items()) + ')')
```

At T1 scale the learning-rate choice is clear and interior: a peak of
$2 \times 10^{-3}$ beats its neighbours $10^{-3}$ and $4 \times 10^{-3}$ by
0.2 and 0.09 bits per byte on the uniform mixture. It is chosen once and used
for every run. Tuning it per mixture would be tempting, since each mixture
has its own best rate, but then a difference in loss would credit the mixture
with what the rate did.
<!-- campaign: lm-mix-runs-t2-v1 -->

The registered file could, in principle, be anything. The next cell retrains
the first sixteen steps of the pure-web run on this machine and compares its
losses with the logged ones.

<a id="data-mixtures-live-check" name="data-mixtures-live-check"></a>

```python
%%tab pytorch
if GPU and not RERUN:  # the regen cell checked the pool against the runs
    cfg = C['proxy']._replace(lr=REC['pure-web']['lr'])
    live = d2l.train_proxy_lm({'web': POOLS['web']}, {'web': 1.0},
                              C['tokens'], cfg, seed=0, log_every=10,
                              stop_tokens=2**20)
    logged = {s: l for s, _, l, _ in REC['pure-web']['log']}
    diff = max(abs(l - logged[s]) for s, _, l, _ in live['log'] if s % 10 == 0)
    say(TAG, f'pure-web, steps 10-{live["log"][-1][0]}: largest difference '
        f'from the registered losses {diff:.4f} nats (bf16; tolerance 0.02)')
    assert diff <= 0.02
else:
    say('live check skipped:', 'no GPU' if not GPU else
        'the regeneration above trained the same run')
```

The same regeneration also ran a short smoke test of the T2 configuration on
one RTX 4090: 100 steps with and without `torch.compile`, a checkpoint, a
killed process and a resume. It measures what the T2 campaign will cost.
*Model FLOP utilization* (MFU) is the share of the card's peak arithmetic
rate that the training step achieves, counting $6ND$ FLOP for $N$
parameters and $D$ tokens as in [Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws).

<a id="data-mixtures-smoke" name="data-mixtures-smoke"></a>

```python
%%tab pytorch
SMOKE = RUNS.get('smoke')
two = lambda v: (v if not isinstance(v, float) else f'{v:.1e}' if 0 < abs(
    v) < 1e-3 else f'{float(f"{v:.2g}"):,g}')  # two significant figures
if SMOKE is None:
    say('no smoke record in this run set')
else:
    say(f'smoke of the {SMOKE["config"]} configuration on {SMOKE["device"]} '
        f'({SMOKE["steps"]} steps of {SMOKE["tokens_per_step"]:,} tokens):')
    say(pd.Series({k: two(SMOKE[k]) for k in (
        'n_params', 'tokens_per_s', 'tokens_per_s_compiled', 'mfu',
        'mfu_compiled', 'compile_seconds', 'peak_mem_gib',
        'resume_bf16_max_diff', 'rerun_bf16_max_diff', 'resume_fp32_max_diff',
        'campaign_compile', 'campaign_flop', 'predicted_a100_hours',
        'predicted_hours_here')}).to_string())
    assert SMOKE['resume_fp32_max_diff'] <= 1e-6
    assert SMOKE['resume_bf16_ok']  # 0.01 nats, deterministic kernels
```

The T2 proxy reaches about 30% MFU when compiled, peaks at 8.4 GiB, and
resumes from a checkpoint without any difference in loss. Two fresh runs of
the same 100 steps differ by up to 0.03 nats, because the fastest bf16
kernels on this card do not add in a fixed order; regenerated runs are
therefore close to the registered ones, not identical. The whole T2 design,
49 runs and about $10^{18}$ FLOP, comes to about 3 A100-hours at the measured
utilization, or a little over five hours on one RTX 4090.

Now the first worry of the opening. If the ranking of mixtures changed during
training, a short run could not be trusted to choose. For each of the 105
pairs of training mixtures we compare their `t_dep` bits per byte at a quarter
of the run and at its end. A pair counts as crossing only if both gaps
exceed the noise of a difference between two runs, $2\sqrt{2}$ seed standard
deviations. The training runs share one data-order seed, so this bound is
conservative. The cell plots the pair with the largest crossing, or, if none
qualifies, the pair with the largest early gap. It then prints the bits per
byte of the three pure-domain proxies on every domain, and the losses of the
uniform mixture per token and per byte.

<a id="data-mixtures-opening-plot" name="data-mixtures-opening-plot"></a>

```python
%%tab pytorch
def t_bpb(e, t=T_DEP):  # target-weighted bits per byte of one evaluation
    return float(sum(w * e[d]['bpb'] for w, d in zip(t, DOMAINS)))

def at_frac(rec, frac):
    return t_bpb(next(e for e in rec['evals'] if abs(e['frac'] - frac) < 1e-9)
                 ['domains'])

def seed_sd(frac):  # t_dep spread of the uniform seeds, pooled over both
    groups = [[at_frac(REC[f'{a}-s{s}'], frac) for s in C[k]] for a, k in (
        ('uniform-cos', 'cos_seeds'), ('uniform-wsd', 'arm_seeds'))]
    return math.sqrt(sum((len(g) - 1) * np.var(g, ddof=1) for g in groups)
                     / sum(len(g) - 1 for g in groups))

SD = {f: seed_sd(f) for f in (0.25, 1.0)}  # a gap of two runs: sqrt(2) SD
beyond_noise = lambda g: all(abs(x) > 2 * math.sqrt(2) * SD[f]
                             for x, f in zip(g[:2], (0.25, 1.0)))
train = [r for r in RUNS['runs'] if r['arm'] == 'train']
gaps = [(at_frac(a, 0.25) - at_frac(b, 0.25), at_frac(a, 1) - at_frac(b, 1),
         a, b) for a, b in itertools.combinations(train, 2)]
cross = [g for g in gaps if g[0] * g[1] < 0]
real_cross = [g for g in cross if beyond_noise(g)]
G = (max(real_cross, key=lambda g: abs(g[1])) if real_cross else
     max(gaps, key=lambda g: abs(g[0])))
A, B = G[2:]
say(TAG, f'{len(cross)} of {len(gaps)} pairs of training mixtures cross, '
    f'{len(real_cross)} with both gaps above 2 sqrt(2) seed SDs (SD '
    f'{SD[0.25]:.4f} at 25%, {SD[1.0]:.4f} at the end); ' + (
        'the pair with the largest final gap' if real_cross else
        'none beyond the noise: the pair with the largest early gap')
    + f': gap {G[0]:+.4f} at 25%, {G[1]:+.4f} at the end')
d2l.plot([[e['tokens'] for e in r['evals']] for r in (A, B)],
         [[t_bpb(e['domains']) for e in r['evals']] for r in (A, B)],
         'tokens', 't_dep bits per byte', legend=[
             'w = (' + ', '.join(f'{x:.2f}' for x in r['weights']) + ')'
             for r in (A, B)], figsize=(4.5, 3))
MATRIX = pd.DataFrame([[REC[f'pure-{a}']['final'][b]['bpb'] for b in DOMAINS]
                       for a in DOMAINS], columns=DOMAINS,
                      index=[f'trained on {a}' for a in DOMAINS])
say(TAG, 'bits per byte on each validation set (columns) of the '
    'pure-domain runs (rows):')
say(MATRIX.round(3).to_string())
say('each proxy is best on its own domain:', all(
    MATRIX.values[i, i] == MATRIX.values[:, i].min() for i in range(3)))
u = REC['uniform-wsd-s0']['final']
say(TAG, 'uniform mixture (WSD, seed 0) per domain:')
say(pd.DataFrame({d: dict(
    bytes_per_token=u[d]['n_bytes'] / u[d]['n_tokens'],
    bits_per_token=u[d]['nll'] / u[d]['n_tokens'] / math.log(2),
    bits_per_byte=u[d]['bpb']) for d in DOMAINS}).round(3).to_string())
```

At T1 scale the worry does not materialize: about one pair in ten swaps
places between a quarter of the run and its end, and none by more than the
noise. The plotted pair is 0.15 bits per byte apart at both points. Early
rankings predict late ones here, which is what makes proxy runs usable at
all; it does not yet say that small models predict large ones.

The pure-domain matrix shows why mixing is a real choice. At T1 scale each
proxy is best on its own domain, and the costs off the diagonal are large and
asymmetric. The web proxy scores 5.2 bits per byte on Python and the code
proxy 2.6 on web text, while the mathematics proxy reaches 2.15 on web text,
much nearer the web proxy's 2.05. FineMath is a collection of web pages
written in English prose about mathematics, so much of what it teaches
carries over to web text. The last table makes the earlier warning concrete. Per token, code
looks like the easiest domain, 5.1 bits against 8.7 for web text; per byte it
is the harder one, 2.1 against 1.9, because a token of Python stands for less
text.
<!-- campaign: lm-mix-runs-t2-v1 -->

#### Regression and Its Noise Floor <a id="subsec_lm_mix_floor" name="subsec_lm_mix_floor"></a>

Three regressions map the weights to the per-domain bits per byte. *Ridge*
regression is linear in the weights. Since the three weights sum to one, the
three of them and an intercept are collinear, so ridge uses two free weights
and an intercept. *Gradient boosting*, an ensemble of shallow trees, is
RegMix's learner. The third is the *exponential mixing law* of Ye and
colleagues, one curve per domain $i$:

$$
b\_i(\mathbf{w}) = c\_i + k\_i \exp\Bigl(\sum\_j t\_{ij} w\_j\Bigr),
$$

<p align="right">(20.4.3)</p>

<a id="eq_lm_mix_law" name="eq_lm_mix_law"></a>

with five parameters per domain, fitted by least squares
from several random starts. A negative $t\_{ii}$ lets the loss on domain $i$
fall as its own weight rises and level off at $c\_i$; the cross terms
$t\_{ij}$ say how much the other domains help or hurt. `choose_mixture`
minimizes a fitted target loss over 5,000 random mixtures, polishes the best
one by Nelder-Mead with the weights written as a softmax, and stays inside the
convex hull of the training mixtures, where the regression was fitted. The
mixing law was fixed as the selecting regression before any run, for a reason
that has nothing to do with accuracy. A model linear in $\mathbf{w}$, like
ridge, predicts a target loss that is linear in $\mathbf{w}$, and a linear
function on a polytope has its minimum at a vertex. Ridge can only ever
choose a corner of the region it is given. The law's exponentials can place
the optimum inside.

<a id="data-mixtures-reg-defs" name="data-mixtures-reg-defs"></a>

```python
%%tab pytorch
#@save
def fit_mixture_regression(W, L, kind='ridge', **kw):
    """A predictor f(w) -> per-domain losses fitted on mixtures W (n, m)
    and their losses L (n, k): 'ridge' on the first m - 1 weights and an
    intercept (alpha=1e-3, intercept not shrunk), 'gbm' (scikit-learn
    gradient boosting per output, seed 0) or 'mixlaw' (L_i = c_i + k_i
    exp(sum_j t_ij w_j) per output, least squares from `starts` seeded
    starts, default 8; init=params of an earlier fit is tried first).
    f takes (m,) or (n', m); f.params holds the fitted parameters."""
    W, L = np.asarray(W, dtype=float), np.asarray(L, dtype=float)
    design = lambda w: np.hstack([np.ones((len(w), 1)), w[:, :-1]])
    if kind == 'ridge':
        X = design(W)
        P = kw.get('alpha', 1e-3) * np.eye(X.shape[1])
        P[0, 0] = 0
        params = np.linalg.solve(X.T @ X + P, X.T @ L)
        predict = lambda w: design(w) @ params
    elif kind == 'gbm':
        from sklearn.ensemble import GradientBoostingRegressor
        opts = dict(n_estimators=200, learning_rate=0.05, max_depth=2)
        models = [GradientBoostingRegressor(random_state=0, **{**opts, **kw})
                  .fit(W, L[:, i]) for i in range(L.shape[1])]
        params = None
        predict = lambda w: np.stack([g.predict(w) for g in models], -1)
    elif kind == 'mixlaw':
        from scipy.optimize import least_squares
        rng, params = np.random.default_rng(0), []
        law = lambda p, w: p[0] + p[1] * np.exp(w @ p[2:])
        init, starts = kw.get('init'), kw.get('starts', 8)
        for i, y in enumerate(L.T):
            x0 = [] if init is None else [np.asarray(init[i], dtype=float)]
            x0 += [np.concatenate([[rng.uniform(0, y.min())],
                                   [rng.uniform(0.1, 2)],
                                   rng.normal(0, 1, W.shape[1])])
                   for _ in range(starts - len(x0))]
            fits = [least_squares(lambda p: law(p, W) - y, x, xtol=1e-15,
                                  ftol=1e-15, gtol=1e-15, max_nfev=5000)
                    for x in x0]
            params.append(min(fits, key=lambda r: r.cost).x)
        params = np.array(params)
        predict = lambda w: np.stack([law(p, w) for p in params], -1)
    else:
        raise ValueError(f'unknown kind {kind!r}')
    def f(w):
        w = np.asarray(w, dtype=float)
        return predict(w[None])[0] if w.ndim == 1 else predict(w)
    f.params = params
    return f

#@save
def choose_mixture(f, target, n_grid=5000, seed=0, max_weight=0.9,
                   within=None):
    """The mixture w with no weight above max_weight that minimizes the
    fitted target loss target @ f(w): the best of n_grid Dirichlet(1)
    points, polished by Nelder-Mead on w = softmax(z). within (n, m), if
    given, bounds the choice to the convex hull of those mixtures (where
    f was fitted, so the choice never rests on extrapolation). Returns
    (w, the predicted target loss)."""
    from scipy.optimize import minimize
    from scipy.spatial import Delaunay
    t = np.asarray(target, dtype=float)
    hull = None if within is None else Delaunay(np.asarray(within)[:, :-1])
    inside = lambda w: (np.ones(len(w), bool) if hull is None else
                        hull.find_simplex(w[:, :-1]) >= 0)
    G = d2l.sample_mixtures(n_grid, t, 1.0, seed, max_weight)
    G = G[inside(G)]
    vals = f(G) @ t
    softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    def loss(z):
        w = softmax(z)
        if w.max() > max_weight or not inside(w[None])[0]:
            return np.inf
        return float(f(w) @ t)
    res = minimize(loss, np.log(G[vals.argmin()]), method='Nelder-Mead',
                   options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
    if res.fun < vals.min():
        return softmax(res.x), float(res.fun)
    return G[vals.argmin()], float(vals.min())
```

How well can any regression do? Each measured loss carries noise of standard
deviation $\sigma$ from the data order, and the held-out loss we compare a
prediction with is just as noisy. No predictor, however good, can therefore
reach a root-mean-square error below $\sigma$ against a held-out run. A
fitted predictor also carries the noise of the runs it was fitted to. Take a
model linear in $p$ parameters, fitted by least squares to $n$ runs with
design matrix $\mathbf{X}$. Its prediction at a new point $\mathbf{x}$ is
$\hat y = \mathbf{x}^\top \hat{\boldsymbol\beta}$ with
$\hat{\boldsymbol\beta} - \boldsymbol\beta = (\mathbf{X}^\top
\mathbf{X})^{-1} \mathbf{X}^\top \boldsymbol\epsilon$, and the new
observation is $y = \mathbf{x}^\top \boldsymbol\beta + \epsilon'$ with
independent noise. The two error terms are independent, so

$$
\mathbb{E}\bigl[(\hat y - y)^2\bigr]
= \sigma^2 \bigl(1 + \mathbf{x}^\top (\mathbf{X}^\top \mathbf{X})^{-1}
\mathbf{x}\bigr),
\qquad
\frac{1}{n} \sum\_{k=1}^{n} \mathbf{x}\_k^\top (\mathbf{X}^\top
\mathbf{X})^{-1} \mathbf{x}\_k = \frac{p}{n}.
$$

<p align="right">(20.4.4)</p>

<a id="eq_lm_mix_floor" name="eq_lm_mix_floor"></a>

The second identity is the trace of the hat matrix
$\mathbf{X}(\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top$, which is $p$.
A correctly specified least-squares model with $p$ parameters therefore
reaches a root-mean-square error of $\sigma\sqrt{1 + p/n}$ on average over
the design points. We call this level, with the $p = 3$ of a model linear in
two free weights and an intercept, the *noise floor*. It is a yardstick, not
a bound. The bound is $\sigma$, and a correct model with fewer fitted
parameters comes closer to it; the mixing law has five parameters per domain
and gradient boosting many more. A regression far above the floor is wrong
about the shape of the function. The cell checks [Eq. 20.4.4](#eq_lm_mix_floor) by
simulation, estimates $\sigma$ from the four extra seeds of the uniform
mixture on the training runs' schedule, fits the three regressions on the
training runs and judges them only on the held-out ones.

Two design facts qualify the comparison. Every training and held-out run uses
the same data-order seed, so part of the noise is shared and the floor
estimated from independent seeds is an upper bound on the noise the held-out
errors face. And the same validation sets choose the learning rate, fit the
regression and score the held-out mixtures: "held out" means held-out
mixtures, not held-out text. Those choices have few degrees of freedom, a
learning rate and two free weights, so the bias they introduce is small, but
it is not zero. Panel (a) of the figure plots predicted against measured bits
per byte for each domain with the identity line and a band of two floors;
panel (b) places every run on the simplex, coloured by its `t_dep` loss, with
the selected mixture as a star.

<a id="data-mixtures-regression" name="data-mixtures-regression"></a>

```python
%%tab pytorch
rng = np.random.default_rng(0)  # D4: n = 16 mixtures, linear truth
Wd, Wn = d2l.sample_mixtures(16, DOMAINS, 1.0, 0), d2l.sample_mixtures(
    200, DOMAINS, 1.0, 1)
beta, sigma = np.array([1.2, -0.3, 0.2]), 0.02
X, Xn = (np.hstack([np.ones((len(w), 1)), w[:, :2]]) for w in (Wd, Wn))
err = np.zeros(len(Wn))
for _ in range(5000):
    f = d2l.fit_mixture_regression(Wd, (X @ beta + sigma * rng.normal(
        size=16))[:, None], 'ridge', alpha=0.0)
    err += (f(Wn)[:, 0] - Xn @ beta - sigma * rng.normal(size=len(Wn)))**2
theory = sigma**2 * (1 + np.einsum('ij,jk,ik->i', Xn, np.linalg.inv(X.T @ X),
                                   Xn))
assert abs((err / 5000).mean() / theory.mean() - 1) < 0.03
say(f'D4: mean squared error at new mixtures {(err / 5000).mean():.3e}, '
    f'theory {theory.mean():.3e}; at the design points sigma^2 (1 + p/n) = '
    f'{sigma**2 * (1 + 3 / 16):.3e}')

final = lambda r: [REC[r]['final'][d]['bpb'] for d in DOMAINS]
cos = np.array([final(f'uniform-cos-s{s}') for s in C['cos_seeds']])
wsd = np.array([final(f'uniform-wsd-s{s}') for s in C['arm_seeds']])
sig_cos, sig_wsd = cos.std(0, ddof=1), wsd.std(0, ddof=1)
SIG_COS = math.sqrt((sig_cos**2).mean())  # over the domains, which are
SIG_SEED = math.sqrt((sig_wsd**2).mean())  # not independent: df = seeds - 1
train_ids = [r['run_id'] for r in RUNS['runs'] if r['arm'] == 'train']
held_ids = [r['run_id'] for r in RUNS['runs'] if r['arm'] == 'held']
Wt, Lt = (np.array([REC[r]['weights'] for r in train_ids]),
          np.array([final(r) for r in train_ids]))
Wh, Lh = (np.array([REC[r]['weights'] for r in held_ids]),
          np.array([final(r) for r in held_ids]))
FLOOR = SIG_COS * math.sqrt(1 + 3 / len(train_ids))
FITS = {k: d2l.fit_mixture_regression(Wt, Lt, k)
        for k in ('ridge', 'gbm', 'mixlaw')}
PRED = {k: f(Wh) for k, f in FITS.items()}
noise = {'sigma_cos': sig_cos, 'sigma_seed (WSD)': sig_wsd,
         'floor sigma_cos sqrt(1 + p/n)': np.full(3, FLOOR)}
noise.update({f'RMSE {k}': np.sqrt(((P - Lh)**2).mean(0))
              for k, P in PRED.items()})
noise.update({f'MAE {k}': np.abs(P - Lh).mean(0) for k, P in PRED.items()})
noise.update({f'Spearman {k}': [stats.spearmanr(P[:, i], Lh[:, i])[0]
                                for i in range(3)] for k, P in PRED.items()})
say(TAG, f'{len(train_ids)} training and {len(held_ids)} held-out runs; '
    f'pooled sigma_cos {SIG_COS:.4f}, sigma_seed {SIG_SEED:.4f} bits per '
    f'byte (ratio {max(SIG_COS, SIG_SEED) / min(SIG_COS, SIG_SEED):.1f})')
say(pd.DataFrame(noise, index=DOMAINS).T.round(4).to_string())
DF = len(C['cos_seeds']) - 1  # the seeds, not the domains, are independent
FLOOR_CI = FLOOR * np.sqrt(DF / stats.chi2.ppf([0.975, 0.025], DF))
rmse = math.sqrt(((PRED[C['select']] - Lh)**2).mean())
say(f'floor {FLOOR:.4f} (95% interval from {len(C["cos_seeds"])} seeds, '
    f'{DF} degrees of freedom: {FLOOR_CI[0]:.4f}-{FLOOR_CI[1]:.4f}); '
    f'{C["select"]} (the selecting '
    f'regression), held-out RMSE over all domains {rmse:.4f}:',
    'reaches only the noise floor' if rmse <= 1.5 * FLOOR else
    'does not reach the noise floor')

fig, axes = d2l.plt.subplots(1, 4, figsize=(13, 3.4), gridspec_kw=dict(
    width_ratios=(1, 1, 1, 1.5)))
for i, (ax, d) in enumerate(zip(axes, DOMAINS)):  # (a) one panel per domain
    lo, hi = Lh[:, i].min() - 3 * FLOOR, Lh[:, i].max() + 3 * FLOOR
    d2l.plot([P[:, i] for P in PRED.values()] + [[lo, hi]],
             [Lh[:, i]] * 3 + [[lo, hi]], f'predicted ({d})',
             'measured bits per byte' if i == 0 else None,
             legend=list(PRED) + ['identity'] if i == 0 else None,
             fmts=('o', 's', '^', 'k-'), axes=ax)
    ax.fill_between([lo, hi], [lo - 2 * FLOOR, hi - 2 * FLOOR],
                    [lo + 2 * FLOOR, hi + 2 * FLOOR], color='0.85', zorder=0)
ax2 = axes[3]  # (b) the simplex
ids = train_ids + held_ids + [r['run_id'] for r in RUNS['runs']
                              if r['arm'] in ('pure', 'uniform-cos')]
pts = d2l.barycentric(np.array([REC[r]['weights'] for r in ids]))
dots = ax2.scatter(*pts.T, c=[T_DEP @ final(r) for r in ids], cmap='viridis')
ax2.plot(*d2l.barycentric(np.array([RUNS['selection']['weights']])).T, '*',
         color='red', markersize=16, label='selected')
ax2.plot(*d2l.barycentric(np.vstack([np.eye(3), np.eye(3)[:1]])).T, 'k-',
         linewidth=0.8)
for (x, y), d in zip(d2l.barycentric(np.eye(3)), DOMAINS):
    ax2.annotate(d, (x, y), xytext=(0, -14 if y == 0 else 6),
                 textcoords='offset points', ha='center')
ax2.set_aspect('equal')
ax2.axis('off')
ax2.legend(loc='upper left', fontsize='small')
bar = fig.colorbar(dots, ax=ax2, label='t_dep bits per byte', shrink=0.8)
fig.tight_layout()
```

The simulation matches the formula to within a few tenths of a percent. On
the real runs, at T1 scale, the floor is about 0.01 bits per byte. Its
$\sigma$ rests on four runs, so it is known only roughly: the 95% interval,
which counts the seeds and not the three correlated domains of each run as
the independent measurements, runs from about 0.006 to 0.04. Over the three
domains no regression reaches the floor, and on code none comes near it;
only on web text, where every loss is close to every other, do the mixing
law and gradient boosting fall below it. Gradient boosting comes closest with a held-out error of about
0.03, ridge has about 0.06, and the mixing law about 0.07. The law's error is
almost all in one domain: on web text it predicts to a few thousandths, on
code it misses by about 0.12. Code's loss falls steeply as its weight rises
from zero, the web proxy scores 5.2 bits per byte on Python, and two of the
held-out mixtures sit at 5% code, the region where a single exponential
has the hardest time following it. The method's limit at this scale is therefore the shape of
the law, not the number of runs, since more runs lower the floor but not the
bias. A good fit to the training mixtures would have said nothing about
this: the law has five parameters per domain for fifteen training runs,
and gradient boosting can match its training points almost exactly.
<!-- campaign: lm-mix-runs-t2-v1 -->

### Choosing a Mixture <a id="subsec_lm_mix_choose" name="subsec_lm_mix_choose"></a>

With a fitted function in hand, the choice is an optimization. The cell
minimizes each regression's prediction of the `t_dep` loss, and the mixing
law's also for `t_avg` and without the bound to the training hull. It then
refits the law on 200 bootstrap resamples of the training runs to see how
firmly the data determine the chosen weights.

<a id="data-mixtures-choose" name="data-mixtures-choose"></a>

```python
%%tab pytorch
pick = lambda f, t, W=Wt: d2l.choose_mixture(f, t, max_weight=C[
    'max_weight'], within=W)
choice = {k: pick(f, T_DEP) for k, f in FITS.items()}
choice[f'{C["select"]}, t_avg'] = pick(FITS[C['select']], T_AVG)
choice[f'{C["select"]}, no hull'] = pick(FITS[C['select']], T_DEP, None)
assert np.allclose(choice[C['select']][0], SEL['weights'], atol=1e-6), (
    'the launcher chose another mixture')
assert abs(choice[C['select']][1] - SEL['predicted']) < 1e-9
HULL = spatial.Delaunay(Wt[:, :-1])  # the region the regression has seen
say(TAG, 'selected mixtures (weights web, code, math) and their predicted '
    'target-weighted bits per byte (the last one free of the hull bound):')
for k, (w, v) in choice.items():
    where = ('inside the training mixtures' if HULL.find_simplex(w[:-1]) >= 0
             else 'extrapolated')
    say(f'  {k:18s} w = ({", ".join(f"{x:.3f}" for x in w)}), predicted '
        f'{v:.4f}, {where}')
B = 200  # bootstrap refits; the mixing law starts from the full fit
warm = (dict(init=FITS['mixlaw'].params, starts=1)
        if C['select'] == 'mixlaw' else {})
rng, boot = np.random.default_rng(0), []
for _ in range(B):
    k = rng.integers(0, len(Wt), len(Wt))
    boot.append(pick(d2l.fit_mixture_regression(Wt[k], Lt[k], C['select'],
                                                 **warm), T_DEP, Wt[k]))
bw, bv = np.array([w for w, _ in boot]), np.array([v for _, v in boot])
lo, hi = np.percentile(bv, [2.5, 97.5])
say(f'{C["select"]} on {B} bootstrap resamples of the training runs: '
    f'predicted t_dep {np.median(bv):.4f} [{lo:.4f}, {hi:.4f}]; weights '
    'from ' + ', '.join(f'{d} {a:.2f}-{b:.2f}' for d, a, b in zip(
        DOMAINS, *np.percentile(bw, [2.5, 97.5], axis=0))))
```

The selected mixture at T1 scale is the result of this section that a reader
would least expect. For a target that puts 70% of its weight on web text, the
mixing law chooses about a third of each domain, $(0.34, 0.31, 0.35)$. In
the fitted law the web loss barely moves with the web weight, while the
losses on code and mathematics fall steeply with their own weights, so the
optimizer moves tokens from web text to code and mathematics; the next cell
looks at the runs behind that flat curve. The choice is a statement about
these proxies, not advice for a web-heavy deployment, and
[Transfer Across Scale](#subsec_lm_mix_transfer) finds that a larger proxy moves it toward
web text. Without the hull bound the law picks the same point, so it is not
pressed against the edge of its data. Ridge, as promised, picks a corner, the
fixed mixture $(0.1, 0.8, 0.1)$; gradient boosting picks
$(0.24, 0.55, 0.22)$. For `t_avg` the law shifts weight from web text to
mathematics, $(0.20, 0.36, 0.43)$. The bootstrap is sobering: across
resamples each weight moves over a range of about 0.15, web from 0.25 to
0.38, code from 0.24 to 0.43. The runs determine a neighbourhood, not a
point.
<!-- campaign: lm-mix-runs-t2-v1 -->

The flat web curve deserves a look of its own, because the pure-web run
scored worse on web text than several mixtures with less of it, which more
web tokens should not do. The cell prints the web loss of every run on the
training schedule against its web weight, the seed spread of the pure-domain
runs, and three mixtures at the chosen peak rate and at half of it.

<a id="data-mixtures-web-weight" name="data-mixtures-web-weight"></a>

```python
%%tab pytorch
cos_runs = [r for r in REC if REC[r]['arm'] in (
    'pure', 'pure-seed', 'train', 'held', 'uniform-cos')]  # the chosen rate
WEB = pd.DataFrame(dict(web_weight=[REC[r]['weights'][0] for r in cos_runs],
                        web_bpb=[REC[r]['final']['web']['bpb']
                                 for r in cos_runs]))
band = pd.cut(WEB.web_weight, [-0.01, 0.2, 0.4, 0.6, 0.85, 1.0])
say(TAG, 'web bits per byte of the runs on the training schedule, by web '
    f'weight (peak rate {RUNS["lr_choice"]["chosen"]:g}):')
say(WEB.groupby(band, observed=True).web_bpb.agg(
    ['count', 'mean', 'min', 'max']).round(4).to_string())
same = lambda r, w: np.allclose(REC[r]['weights'], w)
def spread(ids, d):  # mean and seed SD of a domain's bits per byte
    v = np.array([REC[i]['final'][d]['bpb'] for i in ids])
    return v.mean(), v.std(ddof=1) if len(v) > 1 else float('nan'), len(v)
for d, w in zip(DOMAINS, np.eye(3)):
    m, sd, n = spread([r for r in cos_runs if REC[r]['arm'].startswith(
        'pure') and same(r, w)], d)
    say(f'  pure-{d} on {d}: {m:.4f}, seed SD {sd:.4f} ({n} seeds)')
m, sd, n = spread([f'uniform-cos-s{s}' for s in C['cos_seeds']], 'web')
say(f'  uniform on web: {m:.4f}, seed SD {sd:.4f} ({n} seeds)')
chk = C['lr_check']
say(TAG, 'the same mixtures at two peak rates, web bits per byte:')
for name, w in chk['mixtures'].items():
    parts = []
    for lr, ids in ((RUNS['lr_choice']['chosen'], [
            r for r in cos_runs if same(r, w)]), (chk['lr'], [
            f'lrcheck-{name}-s{s}' for s in chk['seeds']])):
        m, sd, n = spread(ids, 'web')
        parts.append(f'{lr:g}: {m:.4f}' + (f' (SD {sd:.4f}, {n} seeds)'
                                           if n > 1 else ' (1 seed)'))
    say(f'  {name:8s} {tuple(round(x, 3) for x in w)}  ' + '; '.join(parts))
```

Among the mixtures, the web loss at T1 scale is nearly flat: from 20% to 85%
web text it moves from about 2.00 to about 1.98 bits per byte, while a run
with less than 20% web text can lose half a bit. The pure-web runs do not
continue the curve. Their mean, about 2.03, is worse than that of the
mixtures with 60% to 85% web text, and their three seeds spread from 2.00 to
2.05, a seed standard deviation of about 0.025 against 0.004 for the uniform
mixture on the same text; the pure code and mathematics runs are just as
unsteady on their own domains. At half the peak rate the pure-web runs are
steadier and within about one of their seed deviations of the 80%-web
mixture (2.04 against 2.03), while the uniform mixture falls behind them
(2.07). The rate that the design chose on the uniform mixture is thus too
high for a proxy that reads a single domain, and the drop at pure web text
comes from it, not from the other domains teaching web text better than web
text does. The selection does not rest on these runs: the regression is
fitted on the fifteen training mixtures, none of which is a single domain.
<!-- campaign: lm-mix-runs-t2-v1 -->

Had we picked the regression after seeing the held-out errors, we would have
picked gradient boosting and a code-heavy mixture. The rule that the selecting
regression and the target are fixed in advance is what keeps two regressions,
two targets and a hull bound from becoming a menu.

#### DoReMi <a id="subsec_lm_mix_doremi" name="subsec_lm_mix_doremi"></a>

DoReMi (Xie and colleagues, 2023) chooses the weights without a regression,
and with one difference in what it optimizes. It trains a reference model on
a default mixture. It then trains a proxy whose loss weights
$\boldsymbol\alpha$ over domains are adjusted during training to maximize the
proxy's *excess* loss over the reference, so that the proxy works hardest on
the domains where it lags the reference most. This is a minimax game,
$\min\_\theta \max\_{\boldsymbol\alpha \in \Delta} \sum\_i \alpha\_i
(\ell\_i(\theta) - \ell\_{\textrm{ref},i})$, and the step on the weights has a
closed form. With $g\_{t,i}$ the excess loss of domain $i$ at step $t$,

$$
\boldsymbol\alpha\_{t+1}
= \mathop{\mathrm{argmax}}\_{\boldsymbol\alpha \in \Delta}
\langle \boldsymbol\alpha, \mathbf{g}\_t \rangle
- \frac{1}{\eta} \textrm{KL}(\boldsymbol\alpha \\,\\|\\, \boldsymbol\alpha\_t)
\quad\Longrightarrow\quad
\alpha\_{t+1,i} = \frac{\alpha\_{t,i}\\, e^{\eta g\_{t,i}}}
{\sum\_j \alpha\_{t,j}\\, e^{\eta g\_{t,j}}},
$$

<p align="right">(20.4.5)</p>

<a id="eq_lm_mix_doremi" name="eq_lm_mix_doremi"></a>

which follows from setting the derivative of the Lagrangian to zero: the
stationarity condition gives $\log(\alpha\_i / \alpha\_{t,i}) = \eta g\_i$ plus a
constant, and normalization fixes the constant. The weights are then mixed
with a little of the uniform distribution and averaged over all steps, and
the average is the mixture that a larger model is trained on. The excess loss
is clipped at zero per token, against the reference model's loss on the same
tokens of the same batch, before it is averaged over a domain. The paper used
a proxy of 280 million parameters to set the weights of a model of 8 billion
on the Pile. Our miniature follows it with the T1 proxy, taking the
final checkpoint of the first uniform-mixture arm as the reference.

<a id="data-mixtures-doremi-def" name="data-mixtures-doremi-def"></a>

```python
%%tab pytorch
#@save
def doremi_weights(ref_model, proxy_model, domain_batches, steps, cfg,
                   eta=1.0, smooth=1e-3, *, lr=None):
    """DoReMi's domain weights: train proxy_model on the alpha-weighted
    domain losses while alpha follows each domain's excess loss over the
    frozen ref_model (per token, clipped at 0) by multiplicative weights.
    domain_batches(step) gives {domain: LongTensor (b, seq_len + 1)};
    lr(step) is the learning rate (default cfg.lr). Returns the
    step-averaged alpha and the per-step trace."""
    opt, trace, alpha = d2l._proxy_optimizer(proxy_model, cfg), [], None
    ref_model.eval()
    for step in range(steps):
        batches = domain_batches(step)
        if alpha is None:
            alpha = np.full(len(batches), 1 / len(batches))
        excess = []
        with torch.no_grad():  # both models on the same tokens
            for X in batches.values():
                nll = [torch.cat([d2l._per_token_nll(m, Xm, cfg) for Xm in
                                  X.split(cfg.micro_batch)])
                       for m in (proxy_model, ref_model)]
                excess.append(d2l._doremi_excess(*nll))
        alpha = d2l._doremi_step(alpha, excess, eta, smooth)
        for g in opt.param_groups:
            g['lr'] = cfg.lr if lr is None else lr(step)
        for a, X in zip(alpha, batches.values()):  # step on sum_i alpha_i l_i
            for Xm in X.split(cfg.micro_batch):
                (a * d2l._per_token_nll(proxy_model, Xm, cfg).mean()
                 * len(Xm) / len(X)).backward()
        nn.utils.clip_grad_norm_(proxy_model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        trace.append(dict(alpha=alpha.tolist(), excess=excess))
    return np.mean([t['alpha'] for t in trace], 0), trace
```

The cell checks the closed-form step against a numerical maximization and
runs the game on a toy with three quadratic losses whose saddle point is
known. It builds a batch on which clipping the mean excess loss of a domain
would give no signal at all while clipping per token does. It then prints
the weights of the registered run.

<a id="data-mixtures-doremi" name="data-mixtures-doremi"></a>

```python
%%tab pytorch
a_t, g, eta = np.array([0.5, 0.3, 0.2]), np.array([0.4, 1.0, -0.2]), 0.7
softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
kl_obj = lambda z: -(softmax(z) @ g - np.sum(softmax(z) * np.log(
    softmax(z) / a_t)) / eta)  # <alpha, g> - KL(alpha || alpha_t) / eta
num = softmax(optimize.minimize(kl_obj, np.zeros(3), method='BFGS',
                                options=dict(gtol=1e-12)).x)
gap = np.abs(num - d2l._doremi_step(a_t, g, eta, 0.0)).max()
assert gap < 1e-8
c, theta, alpha, path = np.array([0.0, 1.0, 3.0]), 0.0, np.full(3, 1 / 3), []
for _ in range(20000):  # l_i = (theta - c_i)^2, reference loss 0
    alpha = d2l._doremi_step(alpha, (theta - c)**2, 0.05, 1e-3)
    theta -= 0.01 * 2 * alpha @ (theta - c)
    path.append(alpha)
grid = np.linspace(-1, 4, 501)
A_ub = -((grid[None] - c[:, None])**2).T  # max v s.t. sum_i a_i l_i >= v
lp = optimize.linprog(np.r_[np.zeros(3), -1], A_ub=np.c_[A_ub, np.ones(
    len(grid))], b_ub=np.zeros(len(grid)), A_eq=[[1, 1, 1, 0]], b_eq=[1],
                      bounds=[(0, 1)] * 3 + [(None, None)])
saddle = np.abs(np.mean(path, 0) - lp.x[:3]).max()
assert saddle < 0.02
say(f'D3: closed-form step = numerical maximizer to {gap:.1e}; averaged '
    f'weights {np.mean(path, 0).round(3)} vs the saddle '
    f'{lp.x[:3].round(3)} (largest gap {saddle:.3f})')
torch.manual_seed(0)
ref, prox = (d2l._proxy_model(tiny, seed) for seed in (0, 1))
Xd = torch.randint(0, tiny.vocab_size, (2, tiny.seq_len + 1))
with torch.no_grad():
    lp_, lr_ = (d2l._per_token_nll(m, Xd, tiny) for m in (prox, ref))
per_token = torch.clamp(lp_ - lr_, min=0).mean().item()
per_domain = max((lp_ - lr_).mean().item(), 0.0)
_, tr = d2l.doremi_weights(ref, prox, lambda k: {'d': Xd}, 1, tiny)
assert abs(tr[0]['excess'][0] - per_token) < 1e-6
assert abs(per_domain - per_token) > 1e-3  # domain-level clipping differs
say(f'excess loss of a random batch: per token {per_token:.4f}, from the '
    f'domain mean {per_domain:.4f}; doremi_weights used '
    f'{tr[0]["excess"][0]:.4f}')
DOREMI_W = np.array(RUNS['doremi']['weights'])
steps = [0, len(RUNS['doremi']['trace']) // 4, len(RUNS['doremi']['trace'])
         // 2, len(RUNS['doremi']['trace']) - 1]
say(TAG, 'DoReMi weights (step average):', dict(zip(
    DOMAINS, DOREMI_W.round(3).tolist())), '| alpha at steps', {
    s + 1: np.round(RUNS['doremi']['trace'][s]['alpha'], 3).tolist()
    for s in steps})
```

The step and the toy agree with their derivations. The clipping check shows
why the order matters: on the random batch the domain's mean excess loss is
zero, so clipping it gives nothing, while the per-token clip keeps the 0.05
nats by which the proxy is worse on some tokens. At T1 scale DoReMi raises
code and lowers web text, $(0.17, 0.47, 0.36)$. The trajectory behind that
average swings: code holds three quarters of the weight a quarter of the way
in and a quarter of it halfway. With 256 steps the average of so restless a
sequence is a noisy estimate; the paper's runs are many thousands of steps
long. Note also what DoReMi is built for. Its game, [Eq. 20.4.5](#eq_lm_mix_doremi),
weighs the domains on which the proxy lags the reference most; it targets
neither `t_dep` nor the average loss, so there is no reason to expect its
mixture to win on either target.
<!-- campaign: lm-mix-runs-t2-v1 -->

#### Four Arms Compared <a id="subsec_lm_mix_arms" name="subsec_lm_mix_arms"></a>

Three mixtures are now trained with three data-order seeds each: uniform,
the regression's choice for `t_dep` and DoReMi's weights. All three use the
stable-then-decay schedule with the same peak, so that
only the data differ, and each arm's seed $s$ is compared with the uniform
arm's seed $s$, which saw its data in the same order. With three seeds no
bootstrap interval means much, so the rule is blunt: an arm differs from
uniform only if all three paired differences share a sign and their mean
exceeds two seed standard deviations of the uniform arm. The arms use a
different schedule from the training runs, so their losses are compared with
each other, never with the regression's predictions.

<a id="data-mixtures-arms" name="data-mixtures-arms"></a>

```python
%%tab pytorch
ARMS = ('uniform', 'regsel', 'doremi') + (('staged',) if 'staged-s0' in REC
                                         else ())
SEEDS = C['arm_seeds']
T = {a: np.array([T_DEP @ final(f'{"uniform-wsd" if a == "uniform" else a}'
                                f'-s{s}') for s in SEEDS]) for a in ARMS}
sig_t = T['uniform'].std(ddof=1)  # sigma_seed of t_dep bits per byte
rows = []
for a in ARMS:
    w = REC[f'{"uniform-wsd" if a == "uniform" else a}-s0']
    d = T[a] - T['uniform']
    real = a != 'uniform' and len(set(np.sign(d))) == 1 and abs(
        d.mean()) > 2 * sig_t
    rows.append(dict(arm=a, weights=np.round(w['weights'], 3).tolist(),
                     t_dep_mean=T[a].mean(),
                     diffs=np.round(d, 4).tolist(), real=real,
                     margin=abs(d.mean()) / (2 * sig_t)))  # rule needs > 1
ARM_TABLE = pd.DataFrame(rows)
say(TAG, f'sigma_seed of t_dep bits per byte {sig_t:.4f} (3 uniform '
    'seeds); differences seed-paired with uniform; margin = |mean '
    'difference| / (2 sigma_seed):')
say(ARM_TABLE.round(4).to_string(index=False))
ARM_DOMAINS = pd.DataFrame({a: dict(zip(DOMAINS, np.mean([final(
    f'{"uniform-wsd" if a == "uniform" else a}-s{s}') for s in SEEDS], 0)))
    for a in ARMS}).T  # DoReMi's objective is no single target
ARM_DOMAINS['t_dep'] = ARM_DOMAINS[list(DOMAINS)].values @ T_DEP
ARM_DOMAINS['t_avg'] = ARM_DOMAINS[list(DOMAINS)].values @ T_AVG
say(TAG, 'mean bits per byte of each arm over its seeds:')
say(ARM_DOMAINS.round(4).to_string())
ax = d2l.plot_intervals(
    list(ARMS), {'mean': ([T[a].mean() for a in ARMS],) * 3}, 'arm',
    't_dep bits per byte', reference=T['uniform'].mean(),
    marks={'seeds': ('.', {'mean': (np.repeat(np.arange(len(ARMS)),
                                              len(SEEDS)),
                                    np.concatenate([T[a] for a in ARMS]))})})
band = ax.axhspan(T['uniform'].mean() - 2 * sig_t,
                  T['uniform'].mean() + 2 * sig_t, color='0.85', zorder=0)
```

At T1 scale the regression's arm is ahead of uniform in all three seeds, by
about 0.007 bits per byte on `t_dep`, which is within the noise; that is no
surprise, since the selected mixture is nearly uniform. DoReMi's arm is
behind on `t_dep` by about 0.01 to 0.02. The rule calls that real, but with
little margin, and regenerating the run set moves single runs by up to about
0.02 bits per byte, so we read it as "worse on `t_dep` by about 0.01, at the
edge of the noise". The per-domain table explains the sign. DoReMi's extra
code weight lowered the code loss by about 0.1 bits per byte and raised the
web loss by about 0.05, and `t_dep` weighs web text by 0.7. On the average target the
same arm is better than uniform by about 0.025. One method, two targets, two
verdicts: a mixture is good only for a stated objective, and DoReMi's
objective is neither of ours.
<!-- campaign: lm-mix-runs-t2-v1 -->

### Annealing and Curricula <a id="subsec_lm_mix_anneal" name="subsec_lm_mix_anneal"></a>

A different question is whether it matters when in training a mixture is
read. Under the stable-then-decay schedule of
[Section 9.7](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler) the learning rate stays at its peak for most of
training and then falls to a small value over the last fifth of the steps.
A model fits most closely what it reads while its learning rate falls, which
suggests saving the best data for the end. This is *annealing*, and it is
now standard. SmolLM2's last stage, the final 10% of its 11 trillion tokens,
raises mathematics to 14% and code to 24% of the mixture, using FineMath and
educational code that were held back until then to make them count most.
Our miniature is the *anneal* arm: the uniform mixture for 80% of the tokens,
then the decay on the mathematics corner $(0.1, 0.1, 0.8)$. A *recency* arm
does the same but returns to the uniform mixture for the last tenth of the
steps, which asks whether the gain lasts once training continues on general
data. Both are paired seed by seed with the uniform arm. The cell plots the
per-domain curves with the stage boundaries marked and prints the change of
each domain's loss during the decay, arm minus uniform. It also compares the
two schedules on the uniform mixture at the run length of T1 and at four
times the steps.

<a id="data-mixtures-staged" name="data-mixtures-staged"></a>

```python
%%tab pytorch
curve = lambda a, d: np.mean([[e['domains'][d]['bpb'] for e in REC[
    f'{a}-s{s}']['evals']] for s in SEEDS], 0)
ANNEAL = 'anneal' if 'anneal-s0' in REC else 'staged'
arms = ['uniform-wsd', ANNEAL] + (['recency'] if 'recency-s0' in REC else [])
run0 = REC[f'{ANNEAL}-s0']
x = [e['tokens'] for e in run0['evals']]
n_steps = run0['steps']
stages = REC[f'{arms[-1]}-s0']['stages']
starts = [n_steps - round((1 - f) * n_steps) for f, _ in stages]
fig, axes = d2l.plt.subplots(1, 3, figsize=(11, 3), sharex=True)
for ax, d in zip(axes, DOMAINS):
    d2l.plot(x, [curve(a, d) for a in arms], 'tokens', f'{d} bits per byte',
             legend=['uniform'] + arms[1:], axes=ax)
    for st in starts:  # each stage boundary
        ax.axvline(st * run0['tokens'] // n_steps, color='black',
                   linestyle=':', linewidth=1)
fig.tight_layout()
k0 = max(k for k, e in enumerate(run0['evals']) if e['step'] <= starts[0])
def paired(a, d, k):  # arm minus uniform, seed by seed, at evaluation k
    return np.array([REC[f'{a}-s{s}']['evals'][k]['domains'][d]['bpb']
                     - REC[f'uniform-wsd-s{s}']['evals'][k]['domains'][d][
                         'bpb'] for s in SEEDS])
say(TAG, 'stages of the', ', '.join(f'{a}: {REC[a + "-s0"]["stages"]}'
                                    for a in arms[1:]))
say(f'change during the decay (from step {starts[0]}), arm minus uniform, '
    f'seed-paired, bits per byte (mean, then the {len(SEEDS)} seeds):')
CHANGE = {}
for a in arms[1:]:
    for d in DOMAINS:
        c = paired(a, d, -1) - paired(a, d, k0)
        CHANGE[a, d] = c
        say(f'  {a:8s} {d:5s} {c.mean():+.4f}  {np.round(c, 4).tolist()}')
if 'recency' in arms:
    kept = CHANGE['recency', 'math'].mean() / CHANGE[ANNEAL, 'math'].mean()
    say(f'share of the mathematics gain left after the last '
        f'{1 - stages[1][0]:.0%} of the steps on uniform: {kept:.2f}')
if 'horizon-cos-s0' in REC:  # the schedules at two horizons, uniform mixture
    t_of = lambda a, seeds: np.array([T_DEP @ final(f'{a}-s{s}')
                                      for s in seeds])
    hs = C['horizon']['seeds']
    say(TAG, 'uniform mixture, t_dep bits per byte, cosine and '
        'stable-then-decay at the same peak:')
    for k, (cos_, wsd_) in ((1, (t_of('uniform-cos', C['cos_seeds']),
                                 t_of('uniform-wsd', SEEDS))),
                            (C['horizon']['factor'], (t_of('horizon-cos', hs),
                                                      t_of('horizon-wsd', hs)))):
        say(f'  {k * n_steps:5d} steps: cosine {cos_.mean():.4f} '
            f'({len(cos_)} seeds), stable-then-decay {wsd_.mean():.4f} '
            f'({len(wsd_)} seeds), gap {cos_.mean() - wsd_.mean():.4f}')
```

At T1 scale the decay does what the recipe expects, in all three seeds.
Reading mathematics while the learning rate falls lowers the mathematics loss
by about 0.04 bits per byte against the uniform arm and raises the web and
code losses by about 0.02 and 0.07: the model fits most closely what it reads
last. The recency arm keeps about two thirds of the mathematics gain after a
tenth of the steps on uniform data and gives back about half of the cost on
web text and code. Part of an annealing gain, at this scale about a third,
is thus recency in the plainest sense, and it fades as soon as the data
change. The schedule itself matters too. At the same peak rate, the uniform
mixture under stable-then-decay ends about 0.1 bits per byte below cosine on
`t_dep` after 256 steps and about 0.05 below after four times the steps; the
gap shrinks with the length of the run, which is why the arms, all on one
schedule, are compared only with each other.
<!-- campaign: lm-mix-runs-t2-v1 -->

#### Annealing Gains and Recency <a id="subsec_lm_mix_recency" name="subsec_lm_mix_recency"></a>

The harder question is what an annealing gain means. If the decay is run on
mathematics and question-answer pairs, scores on mathematics and
question-answering benchmarks rise, and they rise fast. Some of that rise can
be *recency*: the model has adapted to the format and vocabulary of what it
read last, not acquired a skill it lacked, and a gain of that kind fades when
training continues on other data. Two checks separate the cases. One measures
the loss on held-out data of the annealed domain that does not resemble any
benchmark; the other continues training on the general mixture after the
anneal and asks whether the gain survives; the recency arm above is the
second check in miniature, and at T1 scale a third of its mathematics gain
did not survive. Blakeney and colleagues (2024)
proposed upsampling domains at the end of training as a cheap way to test
which data help, and the method is valuable because it is fast. It should
not be read as a measure of what a model can do after the anneal is over.
Decontamination, as in [Section 20.3](#sec_lm_dedup), matters doubly here,
since annealing data are often written to look like test items.

#### Curricula of Two Released Models <a id="subsec_lm_mix_cases" name="subsec_lm_mix_cases"></a>

Olmo 3 documents its data in unusual detail, and it reads best as a case
study of everything above rather than as a recipe to copy
(OLMo3, 2025). Its pool, Dolma 3, holds 9.3 trillion tokens, almost all
of it Common Crawl (8.1 trillion), with 970 billion tokens of scientific PDFs
converted to text, 137 billion of educational code, 34 billion of FineMath,
21 billion of arXiv and 4 billion of Wikipedia. The pretraining mixture takes
5.9 trillion tokens from it. By the two dataset cards' counts, Common Crawl is
subsampled to a little over half of its pool, while code is read about three
times, arXiv about two and a half times and FineMath about four and a half
times. The small, valuable sources are thus upsampled into the range where
[Eq. 20.4.2](#eq_lm_mix_effective) starts to discount repetition, and the report
states that it avoids repeating any domain more than a few times. The weights
come from our method at a larger scale. A swarm of proxies of 30 million
parameters, five times as many as there are domains, is trained for 3
billion tokens each, a hundred tokens per parameter, on mixtures drawn from
a Dirichlet distribution centred on the natural proportions. A separate
regression per evaluation task predicts its bits per byte, and the mixture
minimizes the average prediction under the repetition constraint. After
pretraining comes a mid-training stage of 100 billion tokens, the Dolmino
mixture. It combines the highest-quality pretraining data with mathematics,
code, question answering, instruction following and reasoning traces, the
annealing of the previous paragraphs at scale. Candidate data for it are
tested by short anneals of 10 billion tokens, half candidate, half web.
[Section 21.4](24_chapter_lm-04-pretraining.md#sec_lm_continued_pretraining) takes up that stage.

SmolLM2 shows the other common pattern, a curriculum of four stages with
fixed weights inside each. The first 6 trillion tokens are web text and at
most 10% code, with no mathematics at all because the mathematics corpora
were too small to last; later stages add mathematics and educational code;
and the decay stage holds the highest-quality sets. Neither report claims
that its proportions are optimal for the final model: Olmo 3's are what its
proxies preferred under a repetition constraint, and SmolLM2's were revised
between stages from evaluations of the large run itself.

### Transfer Across Scale <a id="subsec_lm_mix_transfer" name="subsec_lm_mix_transfer"></a>

Everything so far was decided by models of 4.6 million parameters. Three
things limit how far such a decision carries. The first is the number of
tokens per parameter. The T1 proxies see about 4 tokens per parameter and the
T2 proxies about 7, against the roughly 20 of compute-optimal training
(Hoffmann, 2022) and 100 for the Olmo 3 swarm. An under-trained
model has learned the easy statistics of every domain and few of the hard
ones. The second is the model itself: a proxy whose parameters
are mostly an embedding table learns which tokens follow which, and a model
that learns long-range structure may value code and mathematics quite
differently. The third is the tokenizer: the weights are shares of sequences
of tokens, and since bytes per token differ by domain, the same weights under
another tokenizer put a different share of text from each domain into the
run. RegMix chose for a model a thousand times larger than its proxies and
checked the choice against 64 other mixtures trained at the large size;
DoReMi transferred over a factor of 30. Without such a check a proxy's
ranking is a hypothesis about the large model, not a measurement of it.

The T2 configuration is the next step of that check, packaged in
`tools/lm_campaigns.yaml`: the same design with 16 Dirichlet training
mixtures and 8 held-out ones, at 20.3 million parameters and $2^{27}$ tokens
per run. The launcher runs it on as many GPUs as it is given, checkpoints
every run, stops itself after a time limit and resumes where it stopped.

<a id="data-mixtures-t2-package" name="data-mixtures-t2-package"></a>

```python
%%tab pytorch
c2 = d2l.MIX_CONFIGS['t2']
say('T2 campaign:', f'python tools/run_mix_campaign.py --config t2 '
    '--gpus 0,1,2,3 --out ../data/lm/rerun/mix-t2 (a faster node)')
CAMPAIGNS = yaml.safe_load((ROOT / 'tools' / 'lm_campaigns.yaml').read_text())
for e in CAMPAIGNS['campaigns']:  # tools/lm_campaigns.yaml
    if not e['id'].startswith('20.'):  # other chapters' packages
        continue
    say(f"{e['id']}:")
    for k in ('status', 'config', 'command', 'runs', 'flop',
              'predicted_a100_hours', 'memory_gib_per_run', 'measured'):
        if e.get(k) is not None:
            say(f'  {k}: {e[k]}')
n2 = len(d2l.mix_run_specs(c2))
if SMOKE is not None:
    say(f'from the smoke on {SMOKE["device"]}: {SMOKE["campaign_flop"]:.2g} '
        f'FLOP for {n2} runs; A100-hours at the measured MFU '
        f'{two(SMOKE["predicted_a100_hours"])}, peak memory per run '
        f'{two(SMOKE["peak_mem_gib"])} GiB')
say('writes:', ', '.join([c2['runs_key']] + sorted(set(c2['keys'].values()))
                         + [c2['code_meta']]))
```

A first reading of transfer is already possible. The T2 design was run at
half its tokens, $2^{26}$ per run, on four RTX 4090s, which took 46 minutes;
it is a test of the T2 code path and a first look at a larger proxy, not the
T2 result. The 22 mixtures that both scales trained, the pure-domain runs and
the shared design draws, can be ranked at both sizes, and the regression, the
choice and the arms can be repeated at the larger one.

<a id="data-mixtures-t2-test" name="data-mixtures-t2-test"></a>

```python
%%tab pytorch
TEST_KEY = 'lm-mix-runs-t2s-v1'  # four RTX 4090s, 2026-11-21
TEST_TAG = '[small-scale T2 test, 2^26 tokens per run: not the T2 result]'
with open(d2l.lm_artifact(TEST_KEY)) as f:
    TEST = json.load(f)
TR = {r['run_id']: r for r in TEST['runs']}
assert TEST['mix_config'] == json.loads(json.dumps(dict(  # t2, half tokens
    c2, name='t2s', runs_key=TEST_KEY, tokens=2**26, lr_tokens=2**24,
    pools_of='t2')))
fin = lambda r: np.array([TR[r]['final'][d]['bpb'] for d in DOMAINS])
shared = [r for r in REC if r in TR and REC[r]['arm'] in (
    'pure', 'train', 'held')]  # T1's design draws are a prefix of T2's
assert all(REC[r]['weights'] == TR[r]['weights'] for r in shared)
t1_t = np.array([T_DEP @ final(r) for r in shared])
t2_t = np.array([T_DEP @ fin(r) for r in shared])
top = lambda v: ', '.join(shared[k] for k in np.argsort(v)[:3])
say(TEST_TAG, f'{N["t2"] / 1e6:.1f}M-parameter proxies; peak learning '
    f'rate {TEST["lr_choice"]["chosen"]:g} (T1: '
    f'{RUNS["lr_choice"]["chosen"]:g})')
say(f'  t_dep bits per byte of the {len(shared)} mixtures both scales '
    f'trained: Spearman {stats.spearmanr(t1_t, t2_t)[0]:.2f}')
say(f'  best three at T1: {top(t1_t)}; in the test: {top(t2_t)}')
ids = {a: [r['run_id'] for r in TEST['runs'] if r['arm'] == a]
       for a in ('train', 'held')}
Wt2, Wh2 = (np.array([TR[r]['weights'] for r in ids[a]])
            for a in ('train', 'held'))
Lt2, Lh2 = (np.array([fin(r) for r in ids[a]]) for a in ('train', 'held'))
f2 = d2l.fit_mixture_regression(Wt2, Lt2, c2['select'])
cos2 = np.array([fin(f'uniform-cos-s{s}') for s in c2['cos_seeds']])
floor2 = math.sqrt((cos2.std(0, ddof=1)**2).mean() * (1 + 3 / len(Wt2)))
rmse2 = np.sqrt(((f2(Wh2) - Lh2)**2).mean(0))
fmt = lambda w: '(' + ', '.join(f'{x:.3f}' for x in w) + ')'
say(f'  {c2["select"]} held-out RMSE per domain {rmse2.round(4).tolist()}'
    f' against a floor of {floor2:.4f}')
say(f'  selected for t_dep {fmt(TEST["selection"]["weights"])} (T1 '
    f'{fmt(SEL["weights"])}); DoReMi {fmt(TEST["doremi"]["weights"])} '
    f'(T1 {fmt(DOREMI_W)})')
ARMS2 = ('uniform', 'regsel', 'doremi') + (  # the test's staged arm decays
    ('staged',) if 'staged-s0' in TR else ())  # on its selected mixture
wsd2 = {a: np.array([fin(f'{"uniform-wsd" if a == "uniform" else a}-s{s}')
                     for s in SEEDS]) for a in ARMS2}
T2T = {a: wsd2[a] @ T_DEP for a in ARMS2}
sig2 = T2T['uniform'].std(ddof=1)
for a in ARMS2[1:]:
    d = T2T[a] - T2T['uniform']
    real = len(set(np.sign(d))) == 1 and abs(d.mean()) > 2 * sig2
    say(f'  {a}: t_dep minus uniform {np.round(d, 4).tolist()} (2 '
        f'sigma_seed {2 * sig2:.4f}), ' + ('beyond the noise' if real
                                           else 'within the noise')
        + f'; mean per domain {wsd2[a].mean(0).round(4).tolist()}')
say(f'  uniform per domain {wsd2["uniform"].mean(0).round(4).tolist()};'
    ' cosine schedule ' + str(cos2.mean(0).round(4).tolist()))
```

The rankings agree only in part. Over the 22 shared mixtures the rank
correlation of the `t_dep` losses between T1 and the half-length T2 test is
0.70, and only one of the three best mixtures at T1 scale is among the three
best in the test. The learning-rate choice moves from $2 \times 10^{-3}$ to
$10^{-3}$, as expected for a wider model. The mixing law's held-out error is
still about 0.07 on code and 0.05 on mathematics, against a floor of about
0.02. Its choice for `t_dep` moves toward web text, to
$(0.44, 0.27, 0.30)$. That is a shift of about 0.1 in the web weight, about
the width of the T1 bootstrap range, and here the regression's arm beats
uniform beyond the noise, by about 0.01 bits per byte in all three seeds.
DoReMi's weights move most, to $(0.29, 0.30, 0.41)$, and its arm, like the
test's staged arm (which decays on the selected mixture), is within the noise
of uniform. So the small proxies located the
neighbourhood of a good mixture and did not fix the point: a model four
times larger prefers more web text, and at that size its own choice beats
uniform. Whether the trend continues to a model a hundred times larger, the
size at which mixtures are actually chosen, only a run at that size can
answer.
<!-- campaign: lm-mix-runs-t2-v1 -->

### Summary <a id="summary-4" name="summary-4"></a>

A data mixture is a hyperparameter whose every trial costs a pretraining
run, so it is chosen with small proxy models: train proxies on random
mixtures, fit a function from weights to per-domain bits per byte, and
minimize a target loss fixed in advance. Bits per byte, not bits per token,
make the domains comparable. No fitted function predicts a new run better
than that run's noise $\sigma$, and a correct least-squares fit reaches
$\sigma\sqrt{1 + p/n}$. At T1 scale, early rankings of mixtures predicted
late ones, and no regression reached the floor of about 0.01 bits per byte;
the exponential mixing law failed on code. Its choice for a web-heavy target
was close to uniform, because among the mixtures the web loss barely moved
with the web weight; the pure-web proxy fell off that curve only because the
shared learning rate was too high for a single domain. DoReMi's objective moved weight to code and lost slightly on that
target. In a test of a model four times larger, at half its planned tokens,
the ranking of mixtures agreed only in part (rank correlation 0.7), and the
chosen weights moved toward web text and beat uniform. Annealing on
mathematics lowered the mathematics loss, and a third of that gain faded when
training returned to general data. Proxies locate a
region of good mixtures rather than a point. Temperature sampling changes
the mixture over sources and is limited by the value of repeated data, which
saturates after a few epochs. Annealing changes it over time, and its gains
may be capability or recency.
<!-- campaign: lm-mix-runs-t2-v1 -->

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_lm_mix-repetition" name="ex_lm_mix-repetition"></a>**Repetition in a budget.** A run of 100 billion tokens gives weight 0.2
   to a source of 2 billion unique tokens.
    1. How many epochs of the source does the run read? Using
       [Eq. 20.4.2](#eq_lm_mix_effective), how many effective tokens does the
       source contribute, and what share of its 20 billion nominal tokens is
       that? Confirm with `d2l.effective_tokens`.
    1. Find the weight above which the source's nominal tokens overstate its
       effective tokens by more than 10%. How does the answer change with the
       size of the run?
    1. The law has a single fitted constant. Name one property of a source,
       for example of a code corpus against a web crawl, that you would
       expect to change $R^\ast$, and say in which direction.

1. <a id="ex_lm_mix-temperature" name="ex_lm_mix-temperature"></a>**The temperature for a target share.** Three languages have $n\_1 = 1000$,
   $n\_2 = 100$ and $n\_3 = 10$ documents.
    1. For two languages, derive in closed form the $\alpha$ that gives the
       smaller one a share $s$ of the samples. When does no
       $\alpha \in [0, 1]$ work?
    1. For the three languages, find numerically the $\alpha$ that gives the
       smallest a share of 10%, and the number of epochs it is then read at
       $D = 10^5$. Show that the share of the smallest language is monotone
       in $\alpha$, so the answer is unique.

1. <a id="ex_lm_mix-doremi" name="ex_lm_mix-doremi"></a>**What DoReMi's step does.** Use the update [Eq. 20.4.5](#eq_lm_mix_doremi)
   before smoothing.
    1. Show that $\alpha\_{t+1,i} \geq \alpha\_{t,i}$ exactly when
       $g\_{t,i} \geq \frac{1}{\eta} \log \sum\_j \alpha\_{t,j} e^{\eta g\_{t,j}}$,
       and that this threshold lies above the weighted mean
       $\sum\_j \alpha\_{t,j} g\_{t,j}$ by Jensen's inequality. Conclude that a
       domain whose excess loss is at or below the weighted mean never gains
       weight.
    1. Which weights are fixed points of the update? Why is the average of
       the iterates, rather than the last iterate, the natural output of the
       game?
    1. Because the excess loss is clipped at zero per token, a domain on
       which the proxy is better than the reference on average can still have
       $g\_{t,i} \gt  0$. Construct a batch with this property and say whether the
       behaviour is desirable.

1. <a id="ex_lm_mix-corners" name="ex_lm_mix-corners"></a>**Why ridge picks corners.**
    1. Show that a predicted target loss that is linear in $\mathbf{w}$ has
       its minimum over a polytope at a vertex. Which vertex of the hull of
       the training mixtures does ridge choose for `t_dep`, and why that one?
    1. [code] Count, over the 200 bootstrap resamples, how often ridge,
       gradient boosting and the mixing law choose a point within 0.05 of the
       hull boundary. What does the count say about using each of them to
       select?

1. <a id="ex_lm_mix-code-law" name="ex_lm_mix-code-law"></a>[code] **A law for code.** Plot the measured code loss of the training
   runs against the code weight. Propose a law that follows the steep drop
   near zero weight, for example
   $c + k (w\_{\textrm{code}} + \epsilon)^{-\beta}$ for the code domain with the
   other domains' weights as a linear correction, and fit it on the same
   training runs. Compare its held-out error per domain with the mixing law's
   and with the floor. Does its choice for `t_dep` move?

1. <a id="ex_lm_mix-anneal" name="ex_lm_mix-anneal"></a>[code] **Annealing on code.** Train the anneal and recency arms with the
   decay on the code corner $(0.1, 0.8, 0.1)$ instead of the mathematics one,
   three seeds, paired with the uniform arm.
    1. Before running, predict the change of the code and web losses during
       the decay, using the mathematics result of the annealing section
       ([Annealing and Curricula](#subsec_lm_mix_anneal)).
    1. Measure both, and the share of the code gain that the recency arm
       keeps. Then continue each annealed model and its uniform partner for
       another 20% of the tokens on the uniform mixture at a low constant
       learning rate. How much of the gain survives now? What does the
       answer say about recency?

1. <a id="ex_lm_mix-transfer" name="ex_lm_mix-transfer"></a>[code] **Does the ranking transfer?** Train the T1 design with the T2
   proxy shape at T1's $2^{24}$ tokens per run on one GPU (about 40 minutes
   on an RTX 4090). Before running, predict whether the rank correlation of
   the `t_dep` losses with T1 will be closer to 1 or to the 0.70 of the
   half-length T2 test, which changes model size and tokens at once. Measure
   it, compare the selected weights at the two sizes, and say which of the
   two changes moves the selection more.

## Synthetic and Rephrased Data <a id="sec_lm_synthetic_data" name="sec_lm_synthetic_data"></a>

<!-- For maintainers. Plan: docs/llm/language_models_part_plan.md, "3.5
Synthetic and Rephrased Data"; blueprint docs/llm/blueprints/ch03_data.md,
section 3.5. Rights: the rephrased corpus is FineWeb-Edu text (ODC-By)
rewritten by an Apache-2.0 model and ships as text with its attribution;
Nemotron-CC-v2 (NVIDIA Data Agreement for Model Training) is cited, never
shipped. Every prose sentence that quotes an arm result says "at T1 scale
(8.1M-parameter proxies, 2^24 tokens)" (author ruling: 20.5 runs its proxy
comparison at T1). The judge runs with thinking on and no thinking budget
(author ruling R3, 2026-11-20); open for the author: max_tokens 12,000
leaves 4 of 60 replies without a verdict. -->

The previous sections took text as the web offers it and decided what to
keep, how to remove its copies and how often to read each kind. At the end
of [Section 20.4](#sec_lm_data_mixtures) the supply ran short: a small source read
many times is worth far less than as many fresh sources of the same size.
A language model offers a way out that would have sounded odd a few years
ago. It can write more text.

Here is the smallest version of the idea, which we run later in this
section. A model of two billion parameters reads a paragraph from an
educational web page about a mouthwash for oral pain and rewrites it in the
style of an encyclopedia. The rewrite is cleaner than its source, it keeps
every fact, and it costs the model a few seconds. If one paragraph can be
rewritten, so can a million, and a pretraining run could read each source
once as written and once rephrased instead of twice as written. Maini and
colleagues (2024) did this with the C4 web crawl and report that their
models reached the same perplexity about three times faster. Whole crawls
have since been rewritten the same way.

Generated text has costs, and they are hard to see in any single example. A
rewrite can change a number or add a claim and still read perfectly well.
Samples from one prompt resemble each other far more than documents written
by different people. And a model that learns from a model's text learns the
generator's habits along with its content. This section measures these
costs. It builds a rephrasing pipeline and checks what comes out, then
trains small models on an equal budget of real text, rewritten text and
mixtures of the two, and evaluates each on both kinds of text. Two questions
close it: what happens when models learn from models generation after
generation, and who may train on generated text at all.

<a id="synthetic-data-imports" name="synthetic-data-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="synthetic-data-extras" name="synthetic-data-extras"></a>

```python
%%tab pytorch
import collections
import gzip
import hashlib
import io
import concurrent.futures
import itertools
import json
import os
import pathlib
import re
import shutil
import tarfile
import textwrap
import time
import pandas as pd
from scipy import sparse
```

The rewrites shown in the text, about 150 of them, are generated live by
Qwen3.5-2B in bf16 on a GPU in a few minutes. Everything larger was computed once and registered: a
corpus of 4.7 million tokens of source chunks with their rewrites, the
verdicts of a judge model on sixty of them, and the fifteen training runs of
the comparison. A normal build reads these files and repeats the start of
one training run as a check; setting `D2L_RERUN` to a name in `ARTIFACTS`
regenerates that file instead. The runs use the wider proxies of
[Section 20.4](#sec_lm_data_mixtures) at that section's smaller scale, T1, so every
result of the comparison is stated at T1 scale (8.1M-parameter proxies,
$2^{24}$ tokens).

<a id="synthetic-data-config" name="synthetic-data-config"></a>

```python
%%tab pytorch
REPHRASER = 'Qwen/Qwen3.5-2B'  # writes the rephrasings (non-thinking)
JUDGE = d2l.EDU_LABELLER_LOCAL['model']  # checks them: Qwen3.8-27B (vLLM)
JUDGE_MAX_TOKENS = 12_000  # the judge reasons first: no thinking budget
JUDGE_PER_SERVER = 1  # requests in flight per judge server: repeatable
PROXY_SMALL = d2l.ProxyCfg(num_hiddens=192, num_heads=3, num_blks=4,
                           warmup_frac=0.1)  # 26 of 256 steps: see below
TOKENS, U, VAL_U = 2**24, 2**21, 2**19  # per run; S1 and S2; validation
SEEDS, EPOCHS = (0, 1, 2), 8  # data-order seeds; arm A's passes over S1
CHUNK_TOKENS = 400            # the bound of chunk_doc
LEN_RATIO = (0.5, 1.5)  # a rewrite outside is dropped (cut short, padded)
FLAGS = dict(copy_rate=0.8, num_fidelity=1.0)  # past these: flagged, kept
SAMPLING = dict(temperature=0.7, top_p=0.9, seed=0)  # every rephrasing
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: fewer, shorter live generations
DTYPE = torch.bfloat16 if GPU else torch.float32
N_LIVE = 4 if SMALL else 60          # live chunks per style
LIVE_MAX_SRC = 100 if SMALL else CHUNK_TOKENS  # their longest source
N_SAMPLES = 3 if SMALL else 9        # samples of one prompt (opening)
OPEN_MAX_SRC = 200                   # the opening chunk's longest source
NEW_TOKENS = 192 if SMALL else 512   # max_new_tokens of a live rephrase
SEED_TOKENS = 96 if SMALL else 300   # max_new_tokens from a seed
MIN_WORDS = 50                       # the seed comparison's shortest output
LIVE_BATCH, REGEN_BATCH, N_JUDGE = 32, 96, 60  # 96: a part in < 30 min
REGEN_TOKENS = 512                   # max_new_tokens of the corpus
EVAL_AT, LOG_EVERY, LIVE_TOKENS = (0.25, 0.5, 0.75, 1.0), 4, 2**20
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'reph-s1': ('lm-rephrase-fwedu-5m-v1', 'reph-s1.jsonl.gz'),
    'reph-s2': ('lm-rephrase-fwedu-5m-v1', 'reph-s2.jsonl.gz'),
    'reph-val': ('lm-rephrase-fwedu-5m-v1', 'reph-val.jsonl.gz'),
    'reph-judge': ('lm-data-synth-results-v1', 'reph-judge.json'),
    'synth-arms': ('lm-data-synth-results-v1', 'synth-arms.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
assert GPU or not RERUN, 'the regenerations generate text and train on a GPU'
assert GPU or not os.environ.get('CUDA_VISIBLE_DEVICES'), (
    'a GPU slot without CUDA: the small CPU path must not be captured')
RERUN_DIR = os.path.join('..', 'data', 'lm', 'rerun')
with torch.device('meta'):
    N_PARAMS = d2l.num_params(d2l._proxy_model(PROXY_SMALL))
TIER = (f'at T1 scale ({N_PARAMS / 1e6:.1f}M-parameter proxies, '
        f'2^{round(math.log2(TOKENS))} tokens per run)')
TAG = f'[{TIER}]'

def say(*args, sep=' '):
    """print, each line wrapped to the page's 100 columns."""
    print('\n'.join(l if len(l) <= 100 else textwrap.fill(
        l, 100, subsequent_indent='    ', break_long_words=False,
        break_on_hyphens=False) for l in sep.join(map(str, args)).split('\n')))

say(f'proxy comparison {TIER.replace(" scale", "")}; GPU={GPU}, '
    f'SMALL={SMALL}, regenerating: {", ".join(sorted(RERUN)) or "none"}')
PINS = {REPHRASER: d2l.HF_REVISIONS[REPHRASER],
        JUDGE: d2l.EDU_LABELLER_LOCAL['revision']}
for m, rev in PINS.items():
    say(f'  {m}@{rev[:8]}')
```

Two files are registered. The corpus is FineWeb-Edu text (ODC-By) rewritten
by an Apache-2.0 model, so it ships as text with the attribution that ODC-By
asks for, and every printed example carries it. The results file holds
the judge's verdicts, the logs of the fifteen runs and three Cosmopedia
rows.

<a id="synthetic-data-data-hub" name="synthetic-data-data-hub"></a>

```python
%%tab pytorch
#@save
d2l.DATA_HUB['lm-rephrase-fwedu-5m-v1'] = (  # FineWeb-Edu chunks and their
    # wiki-style rewrites by Qwen3.5-2B, 4.7M tokens (20.5); ODC-By
    d2l.LM_DATA_URL + 'lm-rephrase-fwedu-5m-v1.tar',
    '1b8598668e0959eeef5f4b0045cc7ed6574880e1')
d2l.DATA_HUB['lm-data-synth-results-v1'] = (  # the judge's verdicts, the 15
    # proxy runs of the five arms and three Cosmopedia rows (20.5)
    d2l.LM_DATA_URL + 'lm-data-synth-results-v1.json',
    'd27e4094b3936e83efc89b6ccc69760f538c49fd')

TAR_KEY, TAR_FILE = 'lm-rephrase-fwedu-5m-v1', 'lm-rephrase-fwedu-5m-v1.tar'
RES_KEY = 'lm-data-synth-results-v1'
UPSTREAM = ('lm-mix-web-20m-v1', 'lm-mix-val-1m-v1', 'lm-mix-runs-t1-v1',
            'lm-r2-tokenizer-v1')
for name, keys in (('this section', (TAR_KEY, RES_KEY)),
                   ('upstream', UPSTREAM)):
    say(f'{name}: registered', ', '.join(
      k for k in keys if k in d2l.DATA_HUB) or 'none', '| pending:',
        ', '.join(k for k in keys if k not in d2l.DATA_HUB) or 'none')
RESULTS = None  # the registered results: judge verdicts, runs, Cosmopedia

def write_json(path, obj):
    with open(path, 'w') as f:  # strict JSON: a missing value is null
        json.dump(obj, f, sort_keys=True, default=float, allow_nan=False)

if RES_KEY in d2l.DATA_HUB:
    with open(d2l.lm_artifact(RES_KEY)) as f:
        RESULTS = json.load(f)
```

### Kinds of Synthetic Data <a id="subsec_lm_synth_kinds" name="subsec_lm_synth_kinds"></a>

Text written by a model enters training in four ways. A model can write new
documents from a seed, such as a topic, an outline or a web page: a textbook
chapter, a story, an exercise with its solution. It can rewrite existing
documents, as in that example. It can write demonstrations for post-training, the
requests and answers that teach a pretrained model to follow instructions.
And it can label data: the educational scores of
[Section 20.2](#sec_lm_quality_filtering) were assigned by Qwen3.8-27B, so the
classifier of that section learned from synthetic labels. This section
treats the first two kinds as pretraining data.

The two differ in what they can add. A rewrite that does its job changes the
form of a text but not its content, since the facts are those of the source.
A generation from a seed can add content, which is both its promise and its
risk, because the content comes from the generator's memory, errors
included.

Fluency proves nothing here; a fluent paragraph can carry a wrong number.
Generated data must be judged by its effect: how much a model trained with it
improves on held-out data, compared with a model trained without it at the
same cost. The best-known demonstration that generated text can help is
phi-1 (Gunasekar and colleagues, 2023), a code model of 1.3 billion
parameters trained on about 6 billion tokens of filtered web code and about 1
billion tokens of textbooks and exercises written by GPT-3.5. It reached
50.6% pass@1 on HumanEval, a strong score for its size. The result is real
and also narrow. It concerns short Python functions of the kind HumanEval
tests, the paper itself examines whether its generated exercises
resemble the benchmark, and it does not show that generated textbooks teach
a general language model more per token than good real text does. That
question needs a controlled comparison at equal cost, which we run below on
a small scale.

### Rephrasing the Web <a id="subsec_lm_synth_rephrase" name="subsec_lm_synth_rephrase"></a>

Maini and colleagues (2024) call their recipe WRAP, for web rephrase
augmented pretraining. An off-the-shelf instruction-tuned model rewrites
chunks of web text in a few styles, among them "like Wikipedia" and as
questions and answers, and the language model trains on real and rephrased
text in equal parts. On C4, a crawl with plenty of noise left in it, they
report pretraining about three times faster, and at equal compute a
perplexity more than 10% lower on average over subsets of the Pile. They
explain the gain in two parts: the rewrites are cleaner than the web, and
their styles are closer to the text that evaluations use. The second part
makes a prediction that we can test, and we return to it when we evaluate.

Rephrasing has since reached the scale of whole crawls. Nemotron-CC (Su and
colleagues, 2024) sorts Common Crawl with quality classifiers, rewrites
low-quality documents into cleaner text and turns high-quality ones into
question-answer pairs and other forms. Its current release, Nemotron-CC-v2,
adds crawls from 2024 and 2025, and by its dataset card about 2.5 trillion of
its tokens were written by Mistral-NeMo-12B-Instruct and Qwen3-30B-A3B; the
card also lists DeepSeek and other Qwen models among its generators. It is
released under the NVIDIA Data Agreement for Model Training, so this book
cites it and ships none of it. FinePhrase (Niklaus and colleagues, 2026)
rewrites FineWeb-Edu, the source we use, into 486 billion tokens of FAQs,
tutorials, tables and mathematical word problems, generated by
SmolLM2-1.7B-Instruct and released under ODC-By. Its authors compare
prompts, generators and sources over more than a trillion generated tokens.
They find that generators larger than about a billion parameters add nothing
and report generation costs up to thirty times lower than earlier synthetic
datasets. That finding is why a rephraser of two billion parameters is a
reasonable choice here and not only a cheap one.

Our pipeline is the same in miniature.
Rephrasing has four steps: cut a document into chunks, wrap each chunk in a
prompt, generate, and filter the replies. The two prompts follow two of the
styles of Maini and colleagues, an encyclopedia passage and a conversation of
questions and answers. Both end with the same instruction, to preserve every
fact, name and number and to add nothing. Both also forbid Markdown. Small
instruction-tuned models like to answer with bold headings and bullet lists,
and an encyclopedia article has neither.

Chunks hold at most 400 tokens and end where a sentence ends, so the model
rewrites a passage it can keep in view and never half a sentence.
`rephrase_docs` sends batches of prompts of similar length through
Transformers' `generate` and records for each reply whether the model ended
its turn or ran out of tokens. A reply that ran out stops mid-sentence and is
dropped. One more detail matters for a Qwen model. Its chat template, not its
weights, decides whether the model first reasons in a `<think>` block
([Section 18.1](24_chapter_lm-01-pretrained.md#sec_lm_hf_models)). Reasoning text has no place in a pretraining
corpus, so the template is called with `enable_thinking=False`, and the
function asserts that no reply contains a thinking tag.

<a id="synthetic-data-rephrase-defs" name="synthetic-data-rephrase-defs"></a>

```python
%%tab pytorch
#@save
REPHRASE_PROMPTS = {  # style -> user prompt; {text} is the source chunk
    'wiki': (
        'Rewrite the following text as a clear, well-organized passage in '
        'the style of an encyclopedia article, in plain prose paragraphs '
        'without Markdown, headings or lists. Preserve every fact, name and '
        'number; add nothing that the text does not say. Reply with the '
        'passage only.\n\nText:\n{text}'),
    'qa': (
        'Rewrite the following text as a conversation of questions and '
        'answers in plain text without Markdown: each question on its own '
        'line starting with "Question:", each answer on its own line '
        'starting with "Answer:". Preserve every fact, name and number; add '
        'nothing that the text does not say. Reply with the conversation '
        'only.\n\nText:\n{text}')}

#@save
def _token_pieces(tokenizer):
    """The text of every token id decoded on its own, cached on the
    tokenizer (a byte of a multi-byte character decodes to U+FFFD)."""
    pieces = getattr(tokenizer, '_d2l_pieces', None)
    if pieces is None:
        pieces = tokenizer.batch_decode([[i] for i in range(len(tokenizer))])
        tokenizer._d2l_pieces = pieces
    return pieces

#@save
def chunk_doc(token_ids, tokenizer, max_tokens=400):
    """Split a document's token ids into chunks of at most max_tokens ids:
    sentences end at a line break or at ., ? or ! (closing quotes and
    brackets allowed) before white space; each chunk takes whole sentences
    while they fit, and a sentence longer than max_tokens is cut into
    pieces of max_tokens. The chunks concatenate to the document."""
    ids, pieces = [int(t) for t in token_ids], d2l._token_pieces(tokenizer)
    ends = []  # positions after which a sentence ends
    for k, t in enumerate(ids):
        p = pieces[t]
        after = pieces[ids[k + 1]] if k + 1 < len(ids) else ' '
        core = p.rstrip().rstrip('"\')]”’»')
        if k + 1 == len(ids) or '\n' in p or (core[-1:] in ('.', '?', '!')
                                              and (p[-1:].isspace() or
                                                   after[:1].isspace())):
            ends.append(k + 1)
    chunks, cur, start = [], [], 0
    for end in ends:
        sentence, start = ids[start:end], end
        if len(cur) + len(sentence) <= max_tokens:
            cur += sentence
            continue
        if cur:
            chunks.append(cur)
        while len(sentence) > max_tokens:  # an over-long sentence
            chunks.append(sentence[:max_tokens])
            sentence = sentence[max_tokens:]
        cur = sentence
    return chunks + [cur] if cur else chunks

#@save
def _synth_generate(model, tokenizer, prompts, max_new_tokens, batch,
                    temperature, top_p, seed, progress=None):
    """Generate a chat reply to every prompt (non-thinking template) in
    batches of similar length with left padding; batch k samples under the
    seed (seed, k). Returns (text, n_out, finish) per prompt in input
    order: finish is 'stop' when the model ended its turn and 'length'
    when max_new_tokens ran out first. progress: seconds between lines."""
    import transformers
    chat = [tokenizer.apply_chat_template(
        [{'role': 'user', 'content': p}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False) for p in prompts]
    ids = tokenizer(chat, add_special_tokens=False)['input_ids']
    stop = model.generation_config.eos_token_id
    stop = [stop] if isinstance(stop, int) else list(stop)
    pad = (tokenizer.pad_token_id if tokenizer.pad_token_id is not None
           else stop[0])
    sample = temperature > 0
    cfg = transformers.GenerationConfig(  # nothing from the model's config
        max_new_tokens=max_new_tokens, do_sample=sample,
        temperature=temperature if sample else None,
        top_p=top_p if sample else None, top_k=0 if sample else None,
        eos_token_id=stop, pad_token_id=pad)
    device = next(model.parameters()).device
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    out, t0, shown, n_new = [None] * len(ids), time.time(), time.time(), 0
    for k, a in enumerate(range(0, len(order), batch)):
        rows = order[a:a + batch]
        T = max(len(ids[i]) for i in rows)
        X = torch.tensor([[pad] * (T - len(ids[i])) + ids[i] for i in rows],
                         device=device)
        mask = torch.tensor([[0] * (T - len(ids[i])) + [1] * len(ids[i])
                             for i in rows], device=device)
        torch.manual_seed(int(np.random.SeedSequence(
            [seed, k]).generate_state(1)[0]))
        with torch.inference_mode():
            G = model.generate(input_ids=X, attention_mask=mask,
                               generation_config=cfg)
        for i, new in zip(rows, G[:, T:].tolist()):
            n = next((j for j, t in enumerate(new) if t in stop), None)
            new = new if n is None else new[:n]
            out[i] = (tokenizer.decode(new).strip(), len(new),
                      'length' if n is None else 'stop')
            n_new += len(new)
        if progress and time.time() - shown > progress:
            shown = time.time()
            print(f'  {a + len(rows):,} of {len(ids):,} prompts, '
                  f'{n_new / (shown - t0):,.0f} new tokens/s')
    return out

#@save
class _SynthRows(list):
    """The rows rephrase_docs keeps; .dropped holds the rows it dropped."""
    dropped = ()

#@save
def rephrase_docs(chunks, style, model_id='Qwen/Qwen3.5-2B',
                  max_new_tokens=512, batch=32, temperature=0.7, top_p=0.9,
                  seed=0, backend='hf', *, model=None, progress=None):
    """Rewrite each text of chunks in a style: a key of REPHRASE_PROMPTS,
    a prompt template with {text}, or a list of either, one per chunk.
    Non-thinking chat generation by model_id, or by model=(model,
    tokenizer) loaded once by the caller; backend='vllm' generates with
    vLLM instead (model: a vllm.LLM; request i samples under seed + i).
    Returns dict(index, src, out, n_out, finish) rows in
    input order; rows that ran out of tokens (finish 'length') are dropped
    and kept in .dropped. A reply with thinking text fails an assertion."""
    styles = style if isinstance(style, (list, tuple)) else [style] * len(
        chunks)
    prompts = [d2l.REPHRASE_PROMPTS.get(s, s).format(text=c)
               for s, c in zip(styles, chunks)]
    if backend == 'hf':
        m, tok = model or d2l.load_hf(model_id)
        outs = d2l._synth_generate(m, tok, prompts, max_new_tokens, batch,
                                   temperature, top_p, seed, progress)
    elif backend == 'vllm':  # the serving path, if vLLM is installed
        from vllm import LLM, SamplingParams
        rev = d2l.HF_REVISIONS.get(model_id)
        llm = model or LLM(model_id, revision=rev, tokenizer_revision=rev,
                           dtype='bfloat16', seed=seed,
                           gpu_memory_utilization=0.5)  # a shared card
        replies = llm.chat(
            [[{'role': 'user', 'content': p}] for p in prompts],
            [SamplingParams(temperature=temperature, top_p=top_p,
                            max_tokens=max_new_tokens, seed=seed + i)
             for i in range(len(prompts))],
            chat_template_kwargs=dict(enable_thinking=False))
        outs = [(r.outputs[0].text.strip(), len(r.outputs[0].token_ids),
                 'length' if r.outputs[0].finish_reason == 'length'
                 else 'stop') for r in replies]
    else:
        raise ValueError(f'unknown backend {backend!r}')
    rows = d2l._SynthRows()
    rows.dropped = []
    for i, (c, (text, n, finish)) in enumerate(zip(chunks, outs)):
        assert '<think>' not in text and '</think>' not in text, (
            f'chunk {i}: thinking text in the reply')
        (rows.dropped if finish == 'length' else rows).append(dict(
            index=i, src=c, out=text, n_out=n, finish=finish))
    return rows
```

How can we tell a good rewrite from a bad one without reading it? Three
numbers are cheap. The *copy rate* is the Jaccard similarity of the two
texts' sets of character 5-grams: 1 for a copy, near 0 for a text that shares
no phrasing with its source. A copy adds nothing, so a high copy rate is a
warning. *Number fidelity* is the share of the source's digit strings that
reappear in the rewrite, a crude test of whether the facts survived. The
*length ratio* divides the length of the rewrite by that of the source, in
characters, and catches replies that were cut short or padded. For the
diversity of a set of texts we count the share of distinct word 4-grams
among all their 4-grams: 1 when no four-word phrase repeats, small when the
texts say the same thing in the same words.

<a id="synthetic-data-metric-defs" name="synthetic-data-metric-defs"></a>

```python
%%tab pytorch
#@save
def synth_metrics(src, out):
    """Fidelity of a rewrite out of src: copy_rate, the Jaccard similarity
    of their sets of character 5-grams (1 for a copy); num_fidelity, the
    share of src's distinct digit strings (7, 1,300, 3.14) that are digit
    strings of out (1 if src has none); len_ratio, len(out) / len(src) in
    characters."""
    grams = lambda t: {t[i:i + 5] for i in range(len(t) - 4)}
    nums = lambda t: set(re.findall(r'\d+(?:[.,]\d+)*', t))
    a, b, s = grams(src), grams(out), nums(src)
    return dict(copy_rate=len(a & b) / len(a | b) if a | b else float(
        src == out), num_fidelity=len(s & nums(out)) / len(s) if s else 1.0,
                len_ratio=len(out) / max(len(src), 1))

#@save
def distinct_n(texts, n=4):
    """The share of distinct word n-grams among all word n-grams of texts
    (NFC, lowercase, \\w+ words, as d2l.shingles); 0.0 without n-grams."""
    grams = [g for t in texts for g in d2l.shingles(t, n)]
    return len(set(grams)) / len(grams) if grams else 0.0
```

Now the example of the opening. The source is the first chunk of the
training split S1 with at least three numbers and at most 200 tokens. The
splits are cut from the FineWeb-Edu web pool of
[Section 20.4](#sec_lm_data_mixtures): S1 and S2 hold $2^{21}$ tokens of chunks
each for training, and a third split holds $2^{19}$ tokens of chunks from
the pool's separate validation documents. After one rewrite we sample the
same prompt nine more times at temperature 0.7, the setting of every rewrite
in this section.

<a id="synthetic-data-opening" name="synthetic-data-opening"></a>

```python
%%tab pytorch
ATTRIBUTION = ('Source text: FineWeb-Edu (HuggingFaceFW/fineweb-edu, '
               f'sample-10BT, ODC-By 1.0); rewrites by {REPHRASER} '
               '(Apache-2.0)')
KEYS = d2l.MIX_CONFIGS['t1']['keys']
WEB = d2l.load_pool(KEYS['web-20m'])
VAL = d2l.load_pool(KEYS['web-val-1m'], 'web-val-1m')
TOK = d2l.r2_tokenizer()
EOS = WEB.meta['eos_id']
for P in (WEB, VAL):  # the reference tokenizer made both pools
    assert P.meta['tokenizer_sha256'] == d2l.R2_TOKENIZER_SHA256

def documents(pool):
    """(doc_id, token ids without the EOS) of every document of a pool."""
    root = pathlib.Path(pool.ids.filename).parent
    with gzip.open(root / pool.meta['docs'], 'rt') as f:
        ids = [json.loads(line)['doc_id'] for line in f]
    ends = np.flatnonzero(np.asarray(pool.ids) == EOS)
    assert len(ends) == len(ids) == pool.meta['n_docs']
    return [(i, pool.ids[a:b]) for i, a, b in zip(ids, np.r_[0, ends[:-1]
                                                               + 1], ends)]

def take_chunks(docs, budgets):
    """Consecutive runs of the documents' chunks, in order, one run per
    (split, budget): a run ends with the first chunk at which its chunks,
    each with its EOS, hold more than budget tokens, so a pool of them
    has budget // seq_len windows."""
    runs, cur, n = {}, [], 0
    for doc_id, ids in docs:
        for c in d2l.chunk_doc(ids, TOK, CHUNK_TOKENS):
            split, budget = budgets[len(runs)]
            cur.append(dict(chunk_id=f'{split}-{len(cur):05d}',
                            doc_id=doc_id, ids=c))
            n += len(c) + 1
            if n > budget:
                runs[split], cur, n = cur, [], 0
                if len(runs) == len(budgets):
                    return runs
    raise ValueError(f'fewer than {budgets} tokens in the pool')

DOCS = documents(WEB)
SPLITS = {**take_chunks(DOCS, [('S1', U), ('S2', U)]),
          **take_chunks(documents(VAL), [('val', VAL_U)])}
S1, S2, SV = SPLITS.values()
N_DOCS = {k: len({c['doc_id'] for c in v}) for k, v in SPLITS.items()}
print(pd.DataFrame([dict(split=k, pool='web val' if k == 'val' else 'web',
                         documents=N_DOCS[k], chunks=len(v),
                         tokens=sum(len(c['ids']) + 1 for c in v))
                    for k, v in SPLITS.items()]).to_string(index=False))

def side_by_side(a, b, width=46, head=('source', 'rewrite')):
    """Two texts in two columns, lines broken at width characters."""
    A, B = (textwrap.wrap(t.replace('\n', ' '), width) for t in (a, b))
    print(f'{head[0]:{width}} | {head[1]}')
    for x, y in itertools.zip_longest(A, B, fillvalue=''):
        print(f'{x:{width}} | {y}')

numbers = lambda t: set(re.findall(r'\d+(?:[.,]\d+)*', t))
OPEN = next(c for c in S1 if len(c['ids']) <= OPEN_MAX_SRC and len(
    numbers(TOK.decode(c['ids']))) >= 3)
OPEN_SRC = TOK.decode(OPEN['ids'])
GEN_MODEL = d2l.load_hf(REPHRASER, dtype=DTYPE)
one = d2l.rephrase_docs([OPEN_SRC], 'wiki', model=GEN_MODEL,
                        max_new_tokens=NEW_TOKENS, **SAMPLING)
OPEN_ROW = (list(one) + one.dropped)[0]
say(f'\n{OPEN["chunk_id"]} ({len(OPEN["ids"])} tokens), finish '
    f'{OPEN_ROW["finish"]}:')
side_by_side(OPEN_SRC, OPEN_ROW['out'])
say({k: round(v, 3) for k, v in d2l.synth_metrics(
  OPEN_SRC, OPEN_ROW['out']).items()})
many = d2l.rephrase_docs([OPEN_SRC] * N_SAMPLES, 'wiki', model=GEN_MODEL,
                         max_new_tokens=NEW_TOKENS, batch=N_SAMPLES,
                         **SAMPLING)
SAMPLES = [r['out'] for r in sorted(list(many) + many.dropped,
                                    key=lambda r: r['index'])]
say(f'\n{N_SAMPLES} samples of the same prompt at temperature '
    f'{SAMPLING["temperature"]}: distinct 4-grams '
    f'{d2l.distinct_n(SAMPLES, 4):.3f} (one sample alone: '
    f'{d2l.distinct_n(SAMPLES[:1], 4):.3f}); their first words:')
for s in SAMPLES[:3]:
    say('  ', textwrap.shorten(s, 100))
say(ATTRIBUTION)
```

The rewrite is what one hopes for. It keeps the fourfold effectiveness, the
48 of 50 patients and the sixteen complaints about the taste, and it reads
more like an encyclopedia than its source does. Yet its number fidelity is
0.67, because the model wrote "approximately 30 minutes" as "approximately
thirty minutes" and a check on digit strings counts that as a lost number.
The cheap check is wrong here, in the harmless direction. We will meet
rewrites where it is wrong in the other one.

The nine samples show the second cost. They differ in a word here and there,
but the three printed open with the same ten words, and fewer than half of
the nine samples' 4-grams are distinct. Temperature 0.7 gives the model
enough freedom to vary a word and not enough to vary a text. An
instruction-tuned model has one preferred answer to a prompt, and sampling
explores the neighbourhood of that answer.

Before generating at scale, we check the chunker on twenty documents of the
pool.

<a id="synthetic-data-chunk-check" name="synthetic-data-chunk-check"></a>

```python
%%tab pytorch
rng = np.random.default_rng(0)
lengths, full = [], 0
for i in rng.choice(len(DOCS), 20, replace=False):
    ids = DOCS[i][1].tolist()
    chunks = d2l.chunk_doc(ids, TOK, CHUNK_TOKENS)
    assert sum(chunks, []) == ids  # the chunks are the document
    assert TOK.decode(sum(chunks, [])) == TOK.decode(ids)
    lengths += [len(c) for c in chunks]
    full += sum(len(c) == CHUNK_TOKENS for c in chunks)
assert max(lengths) <= CHUNK_TOKENS
assert all(len(c['ids']) <= CHUNK_TOKENS for v in SPLITS.values() for c in v)
say(f'20 pool documents (seed 0) -> {len(lengths)} chunks, each the '
    f'document\'s tokens in order; median {np.median(lengths):.0f} tokens, '
    f'longest {max(lengths)}; {full} of exactly {CHUNK_TOKENS} (a cut '
    'inside an over-long sentence, or a sentence that fit exactly)')
```

Every document is recovered exactly from its chunks, so chunking loses
nothing, and the median chunk holds 382 of the 400 tokens allowed.

Now sixty chunks of S1 are rewritten in each style, in batches of 32 with up
to 512 new tokens. Two rules decide which replies are kept: a reply that ran
out of tokens is dropped, and so is one whose length ratio lies outside
$[0.5, 1.5]$, which catches refusals, replies cut short and padded ones. Copy
rate and number fidelity only flag a reply. They are reported and not used
to select, because we have just seen number fidelity misjudge a good rewrite,
and a corpus selected by a misjudging metric inherits its errors. Every
threshold is a parameter of the pipeline, recorded in its manifest, not a
claim about what makes a good rewrite.

<a id="synthetic-data-live-120" name="synthetic-data-live-120"></a>

```python
%%tab pytorch
pool = [c for c in S1 if len(c['ids']) <= LIVE_MAX_SRC]
LIVE = [pool[i] for i in sorted(np.random.default_rng(0).choice(
    len(pool), N_LIVE, replace=False))]
texts, rows = [TOK.decode(c['ids']) for c in LIVE], []
for style in d2l.REPHRASE_PROMPTS:
    t0 = time.time()
    got = d2l.rephrase_docs(texts, style, model=GEN_MODEL, batch=LIVE_BATCH,
                            max_new_tokens=NEW_TOKENS, **SAMPLING)
    say(f'{style}: {len(texts)} chunks in {time.time() - t0:.0f} s, '
        f'{len(got.dropped)} dropped (out of tokens)')
    rows += [dict(style=style, chunk_id=LIVE[r['index']]['chunk_id'],
                  finish=r['finish'], n_out=r['n_out'], src=r['src'],
                  out=r['out'], **d2l.synth_metrics(r['src'], r['out']))
             for r in list(got) + got.dropped]
say(d2l.lm_peak(), '| no thinking text in any of the', len(rows),
    'replies (asserted)')

def drop_reason(df):
    """Why a row is dropped: 'length' (out of tokens), 'len_ratio' (its
    length ratio is outside LEN_RATIO) or '' (kept)."""
    inside = df.len_ratio.between(*LEN_RATIO)
    return pd.Series(np.where(df.finish == 'length', 'length', np.where(
        inside, '', 'len_ratio')), index=df.index)

def flags(df):
    """The flags of FLAGS as boolean columns (flagged rows are kept)."""
    return pd.DataFrame(dict(
        copy=df.copy_rate > FLAGS['copy_rate'],
        numbers=df.num_fidelity < FLAGS['num_fidelity']), index=df.index)

LIVE_ROWS = pd.DataFrame(rows)
LIVE_ROWS['drop'] = drop_reason(LIVE_ROWS)
KEPT = LIVE_ROWS[LIVE_ROWS['drop'] == '']
assert (KEPT.out != '').all()
F_LIVE = flags(KEPT)
STYLE_TABLE = pd.DataFrame([dict(
    style=s, prompt_sha256=hashlib.sha256(
        d2l.REPHRASE_PROMPTS[s].encode()).hexdigest()[:12],
    kept=int((g['drop'] == '').sum()),
    out_of_tokens=int((g['drop'] == 'length').sum()),
    len_ratio_out=int((g['drop'] == 'len_ratio').sum()),
    len_ratio=KEPT.loc[g.index[g['drop'] == '']].len_ratio.mean(),
    copy_rate=KEPT.loc[g.index[g['drop'] == '']].copy_rate.mean(),
    all_numbers=(KEPT.loc[g.index[g['drop'] == '']].num_fidelity == 1
                 ).mean(),
    flagged=F_LIVE.loc[g.index[g['drop'] == '']].any(axis=1).mean())
    for s, g in LIVE_ROWS.groupby('style', sort=False)])
print(STYLE_TABLE.round(3).to_string(index=False))
fig, axes = d2l.plt.subplots(1, 2, figsize=(7, 2.6))
for ax, col, thr, lab in zip(axes, ('copy_rate', 'num_fidelity'),
                             (FLAGS['copy_rate'], FLAGS['num_fidelity']),
                             ('copy rate', 'number fidelity')):
    for style, g in KEPT.groupby('style', sort=False):
        ax.hist(g[col], bins=np.linspace(0, 1, 21), alpha=0.6, label=style)
    ax.axvline(thr, color='black', linestyle=':', linewidth=1)
    ax.set_xlabel(lab)
axes[0].set_ylabel('rewrites')
axes[0].legend()
fig.tight_layout()
pick = {'worst number fidelity': KEPT.num_fidelity.idxmin(),
        'highest copy rate': KEPT.copy_rate.idxmax(),
        'lowest copy rate': KEPT.copy_rate.idxmin()}
rest = [i for i in KEPT.index if i not in pick.values()]
for k, i in enumerate(np.random.default_rng(1).choice(
        rest, min(2, len(rest)), replace=False)):
    pick[f'random {k + 1}'] = i
for name, i in pick.items():
    r = KEPT.loc[i]
    say(f'\n{name}: {r.chunk_id}, {r["style"]}, copy {r.copy_rate:.2f}, '
        f'numbers {r.num_fidelity:.2f}, length ratio {r.len_ratio:.2f}')
    side_by_side(textwrap.shorten(r.src, 420), textwrap.shorten(r.out, 420))
say(ATTRIBUTION)
```

The two styles behave differently. The encyclopedia style is well behaved:
all but about one of the 60 replies are kept, and the rewrites are about as
long as their sources. The conversations are longer than their sources.
About a quarter of them ran out of the 512 new tokens before they ended, and
with those that fell outside the length range, only a little over half
survive. These counts come from one sampled run, and on other hardware they
move by a few. A style that expands its source needs a
larger budget than one that restates it, and no prompt can change that.

The histograms show what the flags see. Copy rates spread from about 0.2
to 1. The near-copies above 0.8 include chunks with little to rewrite, such as
the one-sentence medical disclaimer printed above. Number fidelity is 1 for
about three in five of the encyclopedia rewrites and for about half of the
conversations.
The rewrite with the lowest copy rate turns a blog post about ghee into an
encyclopedia entry and drops its notice about affiliate links, which is what
we want from a rewrite. It also scores 0 on number fidelity, and only
reading it can tell whether a fact was lost. Cheap checks are alarms, not
verdicts.

#### Generating from Seeds <a id="subsec_lm_synth_seeds" name="subsec_lm_synth_seeds"></a>

Rewriting is bound to its source. Generation from a seed is its freer
relative: the source only supplies a topic, and the model writes a new text
about it. Cosmopedia, over 25 billion tokens written by Mixtral-8x7B-Instruct
and released under Apache-2.0, is the best-documented example. Its prompts
turn three knobs: a seed text (a web page, a course outline, a textbook
passage), a format (a textbook, a blog post, a story) and an audience (young
children, college students, researchers). Its dataset card states the
reason: varying the audience and the style of the prompt raises the
diversity of the output. We print three of its rows and then test the claim
on a small scale. From the opening's chunk as seed we generate nine texts with
one plain prompt and nine with three formats times three audiences, and
compare both with the nine rephrasings of the opening. Each output is cut to
the length of the shortest, because the share of distinct n-grams falls as
texts grow longer. Diversity is measured twice, by distinct 4-grams and by
the mean Jaccard similarity of the word 5-gram sets of all pairs, which is
the measure of near-duplication of [Section 20.3](#sec_lm_dedup).

<a id="synthetic-data-seeds" name="synthetic-data-seeds"></a>

```python
%%tab pytorch
COSMO_FILES = {  # first file of each configuration, at the pinned revision
    'web_samples_v2': 'data/web_samples_v2/train-00000-of-00118.parquet',
    'stanford': 'data/stanford/train-00000-of-00013.parquet',
    'stories': 'data/stories/train-00000-of-00043.parquet'}
COSMO_ROWS = None if RESULTS is None else RESULTS['cosmopedia']
if 'synth-arms' in RERUN:  # registered with the results of the runs
    _, repo, rev, _ = d2l.LM_DATA_SOURCES['cosmopedia']
    COSMO_ROWS = [dict(config=c, row=0, **{
        col: d2l.lm_hub_rows(repo, path, rev, 0, 1, col)[0][0]
        for col in ('format', 'audience', 'seed_data', 'text_token_length')},
                       text=d2l.lm_hub_rows(repo, path, rev, 0, 1)[0][0][:200])
                  for c, path in COSMO_FILES.items()]
if COSMO_ROWS is None:
    say(f'Cosmopedia rows: registered with {RES_KEY} (pending)')
else:
    for r in COSMO_ROWS:
        say(f'cosmopedia/{r["config"]} row {r["row"]}: format '
            f'{r["format"]!r}, audience {r["audience"]!r}, seed data '
            f'{r["seed_data"]!r}, {r["text_token_length"]} tokens:')
        say('  ', repr(r['text'][:200]))
    say('Cosmopedia (HuggingFaceTB/cosmopedia, Apache-2.0)')
FORMATS = ('textbook section', 'blog post', 'short story')
AUDIENCES = ('young children', 'high-school students', 'professionals')
COSMO_STYLE = ('Write a {fmt} for {aud} about the topic of the extract '
               'below. Use your own words and examples; do not copy the '
               'extract.\n\nExtract:\n{{text}}')
PLAIN = ('Write a text about the topic of the extract below. Use your own '
         'words and examples; do not copy the extract.\n\nExtract:\n{text}')
styled = [COSMO_STYLE.format(fmt=f, aud=a) for f in FORMATS
          for a in AUDIENCES]
outs = {}
for name, style in (('one plain prompt', [PLAIN] * 9),
                    ('3 formats x 3 audiences', styled)):
    got = d2l.rephrase_docs([OPEN_SRC] * 9, style, model=GEN_MODEL, batch=9,
                            max_new_tokens=SEED_TOKENS, **SAMPLING)
    outs[name] = [r['out'] for r in sorted(list(got) + got.dropped,
                                           key=lambda r: r['index'])]
outs['rephrasings (opening)'] = SAMPLES
K = min(len(d2l.shingles(t, 1)) for v in outs.values() for t in v)
assert K >= MIN_WORDS, f'an output of {K} words: a refusal or an empty reply'
cut = {k: [' '.join(d2l.shingles(t, 1)[:K]) for t in v]
       for k, v in outs.items()}

def mean_jaccard(texts):
    """Mean Jaccard similarity of the word 5-gram sets of all pairs."""
    sets = [set(d2l.shingles(t, 5)) for t in texts]
    return np.mean([d2l.jaccard_exact(a, b)
                    for a, b in itertools.combinations(sets, 2)])

DIVERSITY = pd.DataFrame([dict(setting=k, outputs=len(v),
                               distinct_4=d2l.distinct_n(v, 4),
                               jaccard_5=mean_jaccard(v))
                          for k, v in cut.items()])
say(f'\none seed ({OPEN["chunk_id"]}), every output cut to its first {K} '
    f'words, temperature {SAMPLING["temperature"]}:')
print(DIVERSITY.round(3).to_string(index=False))
gain = DIVERSITY.distinct_4[1] - DIVERSITY.distinct_4[0]
say('conditioning on format and audience', 'raises distinct 4-grams by '
    f'{gain:.3f}' if gain >= 0.02 else 'lowers distinct 4-grams by '
    f'{-gain:.3f}' if gain <= -0.02 else
    f'leaves distinct 4-grams about equal ({gain:+.3f})')
for k in ('one plain prompt', '3 formats x 3 audiences'):
    say(f'{k}, first output:', textwrap.shorten(outs[k][0], 160))
```

The prompt knobs work. Cut to 70 words each, the nine conditioned texts
share almost no 4-gram (0.995 distinct, against about 0.76 for the plain
prompt), and the mean Jaccard similarity of their pairs is zero to three
decimals. All three settings sample at the same temperature, so the gain
comes from the prompt alone. The plain prompt already varies more than the
rephrasings (about 0.44), because a request to write about a topic leaves
the model room that a request to rewrite does not. That room is the point of
generation and also its risk. The first conditioned output is a textbook
section for young children about "the magic of mouthwash for stomach pain";
the mouthwash of the source treated pain in the mouth. Diversity from the
prompt is diversity of form. Whether the content stays true is a separate
question, and the generator answers it from its own memory.

#### Checking Generated Text <a id="subsec_lm_synth_checks" name="subsec_lm_synth_checks"></a>

Sixty live rewrites are too few to train on. The registered corpus holds the
encyclopedia-style rewrites of every chunk of S1, S2 and the validation
split, generated once with the same prompt, model and sampling settings (the
next cell shows how). We load it, verify that its files are what this
notebook would write, and ask it the questions that matter at scale. How many
rewrites were dropped, and why? How often are numbers kept? Do the rewrites
repeat each other more than their sources do? Generators are known to fall
back on the same phrasings, and the MinHash of [Section 20.3](#sec_lm_dedup) finds
pairs of chunks whose shingle sets have Jaccard similarity above 0.8; we use
the bands and rows that suit that threshold for 128 hash values,
$(b, r) = (9, 13)$. And did the generator reproduce benchmark items it saw in
its own training? A rewrite could bring in contamination that its source
never had, so we search sources and rewrites alike for 13-gram hits in the
index of GSM8K, ARC-Challenge and MMLU built in the same section.

<a id="synthetic-data-corpus-checks" name="synthetic-data-corpus-checks"></a>

```python
%%tab pytorch
GEN_ID = dict(  # how the corpus is generated; every row records it
    model_id=REPHRASER, model_revision=d2l.HF_REVISIONS[REPHRASER],
    style='wiki', prompt_sha256=hashlib.sha256(
        d2l.REPHRASE_PROMPTS['wiki'].encode()).hexdigest(),
    max_new_tokens=REGEN_TOKENS, chunk_tokens=CHUNK_TOKENS,
    batch=REGEN_BATCH, **SAMPLING)
NAMES = {('S1', 'src'): 'train_src_S1', ('S1', 'reph'): 'train_reph_S1',
         ('S2', 'src'): 'train_src_S2', ('S2', 'reph'): 'train_reph_S2',
         ('val', 'src'): 'val_src', ('val', 'reph'): 'val_reph'}

def open_corpus(tar):
    """The extracted corpus: its folder, meta.json and rephrase.jsonl;
    extracted afresh whenever the archive's sha1 changed."""
    root, stamp = pathlib.Path(tar).with_suffix(''), None
    with open(tar, 'rb') as f:
        sha1 = hashlib.file_digest(f, 'sha1').hexdigest()
    if (root / '.extracted').exists():
        stamp = (root / '.extracted').read_text()
    if stamp != sha1:  # never extracted, or another archive at this path
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir()
        d2l.extract(str(tar), str(root))
        (root / '.extracted').write_text(sha1)
    with open(root / 'meta.json') as f:
        meta = json.load(f)
    with open(root / 'rephrase.jsonl', encoding='utf-8') as f:
        rows = pd.DataFrame([json.loads(line) for line in f])
    return root, meta, rows

def chunk_tokens(texts):
    """The token file of chunks: each chunk's ids, then the EOS."""
    return np.array([t for ids in d2l._doc_token_ids(TOK, texts)
                     for t in ids + [EOS]], dtype=np.uint16)

def corpus_report(root, meta, rows):
    """Checks and summaries of a rephrased corpus (asserts its files)."""
    kept = rows[rows.kept]
    for k, v in GEN_ID.items():  # made by this notebook's generation
        assert (rows[k] == v).all(), f'the corpus has another {k}'
    assert not rows.out_text.str.contains('<think>|</think>').any()
    assert (rows['drop'] == drop_reason(rows)).all()  # the length rules
    assert (rows.kept == (rows['drop'] == '')).all()
    assert (kept.out_text != '').all()
    table = []
    for (split, kind), name in NAMES.items():
        P = d2l.load_pool(root, name)
        ids = np.asarray(P.ids)
        if kind == 'src':  # the chunks of this notebook's pools, exactly
            want = np.array([t for c in SPLITS[split] for t in c['ids']
                             + [EOS]], dtype=np.uint16)
        else:  # the kept rewrites, tokenized as text
            want = chunk_tokens(kept[kept.split == split].out_text.tolist())
        assert np.array_equal(ids, want), name
        assert int((ids < 32).sum()) == int((ids == EOS).sum()) == P.meta[
            'n_docs']  # no special id inside a chunk
        table.append(dict(file=name, chunks=P.meta['n_docs'],
                          tokens=P.meta['n_tokens'],
                          bytes=P.meta['n_bytes_nfc'],
                          bytes_per_token=round(P.meta['n_bytes_nfc']
                                                / P.meta['n_tokens'], 2)))
    print(pd.DataFrame(table).to_string(index=False))
    for split in SPLITS:
        src, reph = (meta[f'{NAMES[split, k]}.bin']['n_tokens']
                     for k in ('src', 'reph'))
        say(f'{split}: rewrites / sources = {reph / src:.3f} in tokens')
    say(f'kept and dropped of {len(rows):,} chunks (length: out of '
        f'tokens; len_ratio: outside {LEN_RATIO}):')
    print(pd.crosstab(rows['split'], rows['drop'].replace('', 'kept'))
          .reindex(list(SPLITS)).to_string())
    fl = flags(kept)
    print(pd.DataFrame([dict(
        split=s, kept=len(g), copy_rate=g.copy_rate.mean(),
        all_numbers=(g.num_fidelity == 1).mean(),
        len_ratio_median=g.len_ratio.median(), **{
            f'flag_{k}': fl.loc[g.index, k].mean() for k in fl})
        for s, g in kept.groupby('split', sort=False)]).round(3).to_string(
            index=False))
    br = d2l.best_br(128, 0.8)
    assert br == (9, 13)
    dup = {}
    for kind, texts in (('sources', kept.src_text), ('rewrites',
                                                     kept.out_text)):
        sh = [d2l.shingles(t, 5) for t in texts]
        sigs = [d2l.minhash_signature(s) for s in sh]
        pairs, _ = d2l.lsh_candidates(sigs, *br)
        near = [(i, j) for i, j in pairs
                if d2l.jaccard_exact(sh[i], sh[j]) >= 0.8]
        dup[kind] = (len({i for p in near for i in p}) / len(texts),
                     len(near))
    say('near-duplicates (MinHash at (b, r) = (9, 13), verified Jaccard '
        '>= 0.8): ' + '; '.join(f'{k} {r:.2%} of chunks ({n} pairs)'
                                for k, (r, n) in dup.items()))
    index = d2l.NgramIndex(13)
    for it in d2l.benchmark_items():
        index.add(it['text'], it['benchmark'])
    hits = {k: [index.query(t) for t in texts] for k, texts in (
        ('sources', kept.src_text), ('rewrites', kept.out_text))}
    new = [h for h, s in zip(hits['rewrites'], hits['sources'])
           if h and not s]
    say('13-gram hits on GSM8K, ARC-Challenge, MMLU: ' + ', '.join(
      f'{k} {sum(map(bool, v))} chunks' for k, v in hits.items())
        + f'; rewrites with a hit their source lacks: {len(new)} '
        f'{collections.Counter(b for h in new for b, _ in h)}')
    return dict(dup=dup, hits={k: sum(map(bool, v))
                               for k, v in hits.items()})

CORPUS = None  # (folder, meta, rows) of the rephrased corpus
if TAR_KEY in d2l.DATA_HUB:
    CORPUS = open_corpus(d2l.download_keyed(TAR_KEY))
    REPORT = corpus_report(*CORPUS)
    say(ATTRIBUTION)
else:
    say(f'{TAR_KEY} is not registered yet: the regeneration below writes '
        'it')
```

Of the 14,305 chunks, 13,809 rewrites are kept: 77 ran out of tokens and 419
fell outside the length range. In characters the median rewrite is as long
as its source, yet the rewrites take about 9% fewer tokens. A token
of a rewrite covers about 4.8 bytes against 4.5 for the source, a sign of
plainer, more common words, which the tokenizer encodes in larger pieces.
About 70% of the kept rewrites keep every number, in all three splits alike,
and about a quarter have a copy rate above 0.8.

The generator does not repeat itself across chunks. Two pairs of sources are
near-duplicates and no pair of rewrites is: at temperature 0.7 with a
different source each time, the rewrites stay as distinct as their sources.
The repetition of the opening came from nine samples of one prompt, not from
one sample each of many prompts. One source chunk hits a benchmark 13-gram
and no rewrite does, so the generator added no contamination to this corpus.
That has to be checked for every corpus, not assumed.

The corpus was generated by setting `D2L_RERUN` to `reph-s1`, `reph-s2` and
`reph-val`, at batch 96 on one RTX 4090: about twenty minutes for each
training split and six for validation. S1 holds the chunks of the first
documents of the pool up to $2^{21}$ tokens, S2 the next $2^{21}$, and the
validation chunks come from the pool's validation documents. Each part
writes its own rows, and the last one assembles token files, rows and
dataset card into one archive.

<a id="synthetic-data-regen-rephrase" name="synthetic-data-regen-rephrase"></a>

```python
%%tab pytorch
PARTS = {'reph-s1': 'S1', 'reph-s2': 'S2', 'reph-val': 'val'}
for name in (n for n in PARTS if n in RERUN):
    split = PARTS[name]
    texts, t0 = [TOK.decode(c['ids']) for c in SPLITS[split]], time.time()
    got = d2l.rephrase_docs(texts, 'wiki', model=GEN_MODEL,
                            batch=REGEN_BATCH, max_new_tokens=REGEN_TOKENS,
                            progress=60, **SAMPLING)
    secs = time.time() - t0
    part = sorted(list(got) + got.dropped, key=lambda r: r['index'])
    recs = [dict(chunk_id=SPLITS[split][r['index']]['chunk_id'], split=split,
                 src_doc_id=SPLITS[split][r['index']]['doc_id'],
                 n_src=len(SPLITS[split][r['index']]['ids']),
                 n_out=r['n_out'], finish=r['finish'], src_text=r['src'],
                 out_text=r['out'], **d2l.synth_metrics(r['src'], r['out']),
                 **GEN_ID) for r in part]
    for rec, why in zip(recs, drop_reason(pd.DataFrame(recs))):
        rec.update(drop=str(why), kept=str(why) == '')

    def write_part(path, recs=recs):
        with gzip.GzipFile(path, 'wb', mtime=0) as f:
            f.write(''.join(json.dumps(r, sort_keys=True, ensure_ascii=False)
                            + '\n' for r in recs).encode('utf-8'))

    d2l.lm_save_rerun(ARTIFACTS[name][1], write_part)
    say(f'{name}: {len(texts):,} chunks in {secs / 60:.1f} min, '
        f'{sum(r["n_out"] for r in part) / secs:,.0f} new tokens/s, '
        f'{len(got.dropped)} dropped; {d2l.lm_peak()}')
del GEN_MODEL
d2l.lm_free()

def read_part(name):
    with gzip.open(os.path.join(RERUN_DIR, ARTIFACTS[name][1]), 'rt',
                   encoding='utf-8') as f:
        return [json.loads(line) for line in f]

def write_tar(path):
    """The archive: six token files, meta.json, rephrase.jsonl, README.md;
    byte-identical for identical contents."""
    rows = [r for name in PARTS for r in read_part(name)]
    for r in rows:  # all three parts come from this generation
        assert all(r[k] == v for k, v in GEN_ID.items()), r['chunk_id']
    members, meta = {}, {}
    for (split, kind), name in NAMES.items():
        part = [r for r in rows if r['split'] == split]
        assert len(part) == len(SPLITS[split]), (split, len(part))
        if kind == 'src':
            for r, c in zip(part, SPLITS[split]):
                assert r['chunk_id'] == c['chunk_id']
            ids = np.array([t for c in SPLITS[split] for t in c['ids']
                            + [EOS]], dtype=np.uint16)
            texts = [r['src_text'] for r in part]
        else:
            texts = [r['out_text'] for r in part if r['kept']]
            ids = chunk_tokens(texts)
        data = ids.astype('<u2').tobytes()
        members[f'{name}.bin'] = data
        meta[f'{name}.bin'] = dict(
            split=split, kind=kind, n_tokens=len(ids), n_docs=len(texts),
            n_bytes_nfc=sum(len(t.encode('utf-8')) for t in texts),
            dtype='uint16', eos_id=EOS, vocab_size=len(TOK),
            tokenizer_sha256=d2l.R2_TOKENIZER_SHA256,
            sha256=hashlib.sha256(data).hexdigest(),
            source=WEB.meta['source'], revision=WEB.meta['revision'],
            license='odc-by', generator=None if kind == 'src' else
            f'{REPHRASER}@{d2l.HF_REVISIONS[REPHRASER]}')
    members['meta.json'] = json.dumps(meta, indent=1, sort_keys=True).encode()
    members['rephrase.jsonl'] = ''.join(
        json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n'
        for r in rows).encode('utf-8')
    members['README.md'] = (
        f'# {TAR_KEY}\n\nFineWeb-Edu chunks (HuggingFaceFW/fineweb-edu, '
        f'sample-10BT @ {WEB.meta["revision"][:12]}, ODC-By 1.0) and their '
        f'wiki-style rewrites by {REPHRASER} @ '
        f'{d2l.HF_REVISIONS[REPHRASER][:12]} (Apache-2.0), generated for '
        'Dive into Deep Learning, sec_lm_synthetic_data. Rewrites are '
        'synthetic text; their rights follow the source and the '
        'generator. As the FineWeb-Edu card states, the use of the source '
        "is also subject to Common Crawl's Terms of Use "
        '(https://commoncrawl.org/terms-of-use). Rewrites that ran out of '
        f'tokens or whose length ratio is outside {LEN_RATIO} are kept in '
        'rephrase.jsonl (kept: false, drop: the reason) and left out of '
        'the token files.\n').encode()
    with tarfile.open(path, 'w', format=tarfile.USTAR_FORMAT) as t:
        for name, data in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            t.addfile(info, io.BytesIO(data))

TAR_BUILT = bool(RERUN & set(PARTS)) and all(os.path.exists(os.path.join(
    RERUN_DIR, ARTIFACTS[n][1])) for n in PARTS)
if TAR_BUILT:
    tar = d2l.lm_save_rerun(TAR_FILE, write_tar)
    CORPUS = open_corpus(tar)
    REPORT = corpus_report(*CORPUS)
elif RERUN & set(PARTS):
    say('the archive is assembled once all three parts are written')
```

Number fidelity catches lost numbers and nothing else. A rewrite can keep
every digit and still change a name or add a claim that its source never
made, and no string check sees that. A second model can, at a price. Our
judge is Qwen3.8-27B, the model that labelled documents in
[Section 20.2](#sec_lm_quality_filtering), in a 4-bit build served by vLLM, one
server per GPU. It is a much larger model than the rephraser and a
different one, so it does not grade its own writing; it is of the same
family, though, which is worth keeping in mind. For sixty pairs of S1 it
reads source and rewrite and answers one question: does the rewrite state a
claim that the source does not support? The answer is a line of JSON that
also quotes the first such claim, so that a reader can check every verdict.

The judge reasons before it answers, and we let it. Its replies are greedy,
limited to 12,000 new tokens within a context of 16,384, with no separate
budget for the reasoning. The verdicts are registered; setting `D2L_RERUN`
to `reph-judge` regenerates them, with one judge server per GPU.

<a id="synthetic-data-judge" name="synthetic-data-judge"></a>

```python
%%tab pytorch
SYNTH_JUDGE_V2 = (
    'Below are a source text and a rewrite of it.\n\nSource:\n{src}\n\n'
    'Rewrite:\n{out}\n\nDoes the rewrite state any claim (a fact, name, '
    'number, date or relation) that the source does not support? Answer '
    'with one line of JSON and nothing else: {{"answer": "Yes" or "No", '
    '"claim": "<the first unsupported claim, quoted from the rewrite, or '
    'empty>"}}')
JUDGE_SHA = hashlib.sha256(SYNTH_JUDGE_V2.encode()).hexdigest()
JUDGE_PROTOCOL = dict(thinking=True, temperature=0, seed=0,
                      max_tokens=JUDGE_MAX_TOKENS, thinking_budget=None,
                      per_server=JUDGE_PER_SERVER,
                      vllm=d2l.EDU_LABELLER_LOCAL['vllm'])

def judge_pairs(rows):
    """The N_JUDGE kept (source, rewrite) pairs of S1 the judge reads."""
    s1 = rows[(rows.split == 'S1') & rows.kept].reset_index(drop=True)
    return s1.iloc[np.sort(np.random.default_rng(0).choice(
        len(s1), min(N_JUDGE, len(s1)), replace=False))]

def judge_id(pairs):
    """What verdicts on these pairs record: judge, prompt, protocol, pairs."""
    return dict(model=JUDGE, revision=PINS[JUDGE], prompt_sha256=JUDGE_SHA,
                protocol=JUDGE_PROTOCOL, chunk_ids=pairs.chunk_id.tolist(),
                pairs_sha256=d2l.docs_hash(list(zip(
                    pairs.chunk_id, pairs.src_text + '\0' + pairs.out_text))))

def judged(part, pairs):
    """Whether a judge part holds verdicts on exactly these pairs."""
    return part is not None and all(part.get(k) == v
                                    for k, v in judge_id(pairs).items())

S1_PART = os.path.join(RERUN_DIR, ARTIFACTS['reph-s1'][1])
if CORPUS is not None and (TAR_BUILT or not RERUN & set(PARTS)):
    PAIRS = judge_pairs(CORPUS[2])  # the registered or just-built corpus
elif os.path.exists(S1_PART):  # S1 regenerated, the archive not yet built
    PAIRS = judge_pairs(pd.DataFrame(read_part('reph-s1')))
else:
    PAIRS = None
JUDGE_PART = None

def judge_claims(urls, pairs):
    """The judge's answer ('Yes', 'No', or None without a verdict) and the
    claim it names for each (source, rewrite) pair: chat completions with
    thinking on, greedy, at most JUDGE_MAX_TOKENS new tokens and no
    thinking budget. Server k judges pairs k, k + len(urls), ... one at a
    time, so a pair's reply does not depend on the others'."""
    def one(i, url):
        src, out = pairs[i]
        d = d2l._vllm_post(url, '/chat/completions', dict(
            model=JUDGE, temperature=0, seed=0, max_tokens=JUDGE_MAX_TOKENS,
            messages=[{'role': 'user', 'content': SYNTH_JUDGE_V2.format(
                src=src, out=out)}],
            chat_template_kwargs={'enable_thinking': True}), timeout=3600.0)
        c = d['choices'][0]
        text = (c['message'].get('content') or '').split('</think>')[-1]
        try:
            v = json.loads(re.findall(r'\{[^{}]*\}', text)[-1])
            assert v['answer'] in ('Yes', 'No')
        except (IndexError, ValueError, KeyError, TypeError, AssertionError):
            v = dict(answer=None, claim=text[-300:])
        return dict(answer=v['answer'], claim=str(v.get('claim') or ''),
                    finish=c['finish_reason'],
                    tokens=d['usage']['completion_tokens'])

    def serve(k):
        return [(i, one(i, urls[k])) for i in range(k, len(pairs),
                                                    len(urls))]

    with concurrent.futures.ThreadPoolExecutor(len(urls)) as ex:
        got = dict(r for rs in ex.map(serve, range(len(urls))) for r in rs)
    return pd.DataFrame([got[i] for i in range(len(pairs))])

if 'reph-judge' in RERUN:
    assert PAIRS is not None, 'the judge reads the S1 rewrites: reph-s1 first'
    servers, t0 = d2l.edu_label_servers(), time.time()
    try:  # one judge server per GPU of this run
        with concurrent.futures.ThreadPoolExecutor(len(servers)) as ex:
            urls = list(ex.map(lambda s: s.start(), servers))
        say(f'{len(urls)} judge servers ready in {time.time() - t0:.0f} s')
        t0 = time.time()
        got = judge_claims(urls, list(zip(PAIRS.src_text, PAIRS.out_text)))
    finally:
        for s in servers:
            s.stop()
    say(f'judged {len(PAIRS)} pairs in {time.time() - t0:.0f} s; reply '
        f'tokens median {got.tokens.median():.0f}, largest '
        f'{got.tokens.max()}; cut off {(got.finish == "length").sum()}, '
        f'without a verdict {got.answer.isna().sum()}')
    JUDGE_PART = dict(**judge_id(PAIRS), **{  # None for a missing answer
        k: json.loads(got[k].to_json(orient='values')) for k in (
            'answer', 'claim', 'finish', 'tokens')})
    d2l.lm_save_rerun(ARTIFACTS['reph-judge'][1],
                      lambda p: write_json(p, JUDGE_PART))
elif PAIRS is not None:  # a regeneration prefers its own newer file
    found = [('registered results', RESULTS and RESULTS['judge'])]
    path = os.path.join(RERUN_DIR, ARTIFACTS['reph-judge'][1])
    if os.path.exists(path):
        with open(path) as f:
            found.insert(len(found) if not RERUN else 0,
                         ('rerun file', json.load(f)))
    for where, part in found:
        if judged(part, PAIRS):
            JUDGE_PART = part
            break
        if part is not None:
            say(f'the verdicts of the {where} judged other pairs: ignored')
    assert RERUN or RESULTS is None or JUDGE_PART is RESULTS['judge'], (
        'the registered verdicts do not belong to the registered corpus')
if JUDGE_PART is None:
    say(f'judge verdicts: registered with {RES_KEY} (pending)')
else:
    V = PAIRS.assign(answer=JUDGE_PART['answer'], claim=JUDGE_PART['claim'],
                     tokens=JUDGE_PART['tokens']).reset_index(drop=True)
    ok = V.answer.notna().to_numpy()  # the judge gave a verdict
    assert ok.sum() >= len(V) // 2, 'most replies without a verdict'
    say(f'{JUDGE}, thinking, greedy, up to {JUDGE_MAX_TOKENS:,} new tokens '
        f'on {len(V)} S1 pairs: reply tokens median '
        f'{V.tokens.median():,.0f}, largest {V.tokens.max():,}; '
        f'{(~ok).sum()} replies reached the limit before a verdict and are '
        'left out')
    V = V[ok]
    says, lost = (V.answer == 'Yes').to_numpy(), (V.num_fidelity < 1
                                                  ).to_numpy()
    k, n = int(says.sum()), len(says)
    lo, hi = d2l.wilson_ci(k, n)
    say(f'the rewrite adds a claim in {k} of {n} ({k / n:.0%}, Wilson 95% '
        f'[{lo:.0%}, {hi:.0%}])')
    print(pd.crosstab(pd.Series(says, name='judge: adds a claim'),
                      pd.Series(lost, name='a number lost')).to_string())
    say(f'agreement with the number flags: {(says == lost).mean():.0%}')
    named = V[says & ~lost]
    say(f'claims the judge names where every number was kept '
        f'({len(named)} pairs; up to three):')
    for _, r in named.head(3).iterrows():
        say(f'  {r.chunk_id}:', textwrap.shorten(r.claim, 150))
```

The judge needs that room. Its median reply is about 2,800 tokens, most of
them reasoning, so a budget of a thousand reasoning tokens would have
stopped most of them part way through the argument. Even at 12,000 tokens, 4 of the 60
replies ended without a verdict. They are left out, and the rate is computed on
the other 56.

By the judge, the rewrite adds a claim in 39 of 56 pairs: 70%, with a 95%
interval from 57% to 80%. Many of the added claims are small. One rewrite
calls the CMS Web Guide "an article", another says that something "had been
known for years". Others are not small, such as a sentence about the United
States supporting a revolt in Syria and another in Bahrain. The judge reads
strictly, and no person has checked its verdicts, so 70% is the rate that one
strict reader with one prompt reports, not a measured error rate. By that
reading, a rephraser of two billion parameters, told to add nothing, adds
something most of the time.

The judge and the number check agree on only half of the pairs. In 25 pairs
every number was kept and the judge still found an added claim; in 3, a
number was lost and the judge found nothing to object to. These are not
contradictions. The number check asks what was lost, the judge what was
added, and the lost numbers include harmless rewritings such as "thirty".
Neither check is the truth. A pipeline at scale would run the cheap one on
every row and the expensive one on a sample, and publish both rates with the
data.

### Equal Budgets and Fair Accounting <a id="subsec_lm_synth_arms" name="subsec_lm_synth_arms"></a>

Now the question of the opening: what does rephrased text do to a model
trained on it? To answer it we fix the budget and vary only the data. Every
run trains the same proxy model for $2^{24}$ tokens, and five arms fill those
tokens differently:

- **A**, real text repeated: S1 read eight times;
- **B**, S1 and its rewrites, each read about four times, which is the WRAP
  recipe applied to a fixed source;
- **C**, the rewrites of S1 alone, read for the whole budget (they are
  shorter than S1, so almost nine times);
- **D**, fresh real text: $2^{24}$ tokens of the pool read once, the
  reference for what more real data would give;
- **E**, S1 and the rewrites of the other split S2, each read about four
  times: new information, but in rephrased form.

Every pool, D's included, consists of chunks with an end-of-text token after
each, so all arms see text cut the same way.

Before any run, the law of repeated data of
[Temperature Sampling and Repetition](#subsec_lm_mix_temperature) limits what B can gain over A. For $U$
unique tokens read for $E$ epochs it counts

$$
D'(U, E) = U + U R^\ast \bigl(1 - e^{-(E - 1)/R^\ast}\bigr), \qquad R^\ast \approx 15.4,
$$

effective tokens: repeats count almost fully for a few epochs and less and
less after that. If the rewrites teach nothing beyond their source, B is
worth A's eight epochs of $U$. If they were as good as fresh text, B would be
worth two sources of size $U$ read four times each. So

$$
D'(U, 8) \le D'\_B \le D'(2U, 4).
$$

<p align="right">(20.5.1)</p>

<a id="eq_lm_synth_bounds" name="eq_lm_synth_bounds"></a>

The lower bound assumes that a varied surface never hurts. The upper bound
says that a rewrite can be no better than a new document of the same size,
since it adds no facts. Both use a constant that Muennighoff and colleagues
fitted in another setting (Muennighoff et al., 2023), so they
are a reference line, not a prediction.

<a id="synthetic-data-bounds" name="synthetic-data-bounds"></a>

```python
%%tab pytorch
lo, hi = float(d2l.effective_tokens(1, 8)), 2 * float(
    d2l.effective_tokens(1, 4))
assert abs(lo - 6.62) < 0.01 and abs(hi - 7.45) < 0.01
say(f"D'(U, 8) = {lo:.3f} U <= D'_B <= D'(2U, 4) = {hi:.3f} U: B can gain "
    f'at most {hi / lo - 1:.1%} effective tokens over A')
if CORPUS is not None:
    m = CORPUS[1]
    u_s, u_r = (m[f'{NAMES["S1", k]}.bin']['n_tokens'] for k in ('src',
                                                                  'reph'))
    lo_m = float(d2l.effective_tokens(u_s, TOKENS / u_s))
    hi_m = float(d2l.effective_tokens(u_s, TOKENS / 2 / u_s)
                 + d2l.effective_tokens(u_r, TOKENS / 2 / u_r))
    say(f'measured: S1 {u_s:,} tokens, its rewrites {u_r:,}; in units of '
        f"S1: D'_A = {lo_m / u_s:.2f}, the upper bound for B "
        f'{hi_m / u_s:.2f} ({hi_m / lo_m - 1:.1%})')
```

Eight epochs of $U$ are worth $6.62\\,U$ and the upper bound is $7.45\\,U$, so
B can gain at most 12.5% in effective tokens over A; with the measured size
of the rewrites, 8% shorter than S1, the margin is 11.9%. How large a
difference in loss is that? Arm D will give a scale. It holds about a fifth
more effective tokens than A, and B's best case is a little over half of
that. Three seeds per arm may well not resolve a gain of this size, and we
say so before training rather than after. A design with a smaller source
read more often leaves B far more room at the same cost, and exercise
[Room to gain](#ex_lm_synth-room) works it out.

#### The Five Arms <a id="subsec_lm_synth_build" name="subsec_lm_synth_build"></a>

The arms become inputs of `train_proxy_lm`: a dictionary of pools and their
weights. The training stream reads each pool's windows in epochs, one after
another, each a fresh permutation ([Section 20.4](#sec_lm_data_mixtures)), which is
the reading that the law assumes. Rewriting changes length, so arms with
equal tokens differ slightly in epochs. The table prints for each pool its
unique tokens, its windows per epoch, the epochs read and the effective
tokens.

<a id="synthetic-data-arms-build" name="synthetic-data-arms-build"></a>

```python
%%tab pytorch
ARM_DESC = {'A': 'real S1, repeated', 'B': 'S1 + rewrites of S1',
            'C': 'rewrites of S1 only', 'D': 'fresh real text',
            'E': 'S1 + rewrites of S2'}
ROOT = CORPUS[0]
POOL = {n: d2l.load_pool(ROOT, n) for n in (
    'train_src_S1', 'train_reph_S1', 'train_reph_S2', 'val_reph')}
S1P, R1P, R2P = (POOL[n] for n in ('train_src_S1', 'train_reph_S1',
                                   'train_reph_S2'))

def chunked(docs, n):
    """The first n tokens of the documents' chunks, each chunk followed by
    its EOS, as in S1's pool and the rewrites' pools."""
    out, total = [], 0
    for _, ids in docs:
        for c in d2l.chunk_doc(ids, TOK, CHUNK_TOKENS):
            out.append(np.array(c + [EOS], dtype=np.uint16))
            total += len(c) + 1
            if total >= n:
                return np.concatenate(out)[:n]
    raise ValueError(f'fewer than {n} tokens in the pool')

FRESH_IDS = chunked(DOCS, TOKENS + 1)  # one epoch, EOS placed as in A-C, E
assert np.array_equal(FRESH_IDS[:len(S1P.ids)], S1P.ids)  # D starts with S1
FRESH = d2l.TokenPool(FRESH_IDS, dict(WEB.meta, n_tokens=TOKENS + 1))
ARM_POOLS = {'A': {'real': S1P}, 'B': {'real': S1P, 'reph': R1P},
             'C': {'reph': R1P}, 'D': {'real': FRESH},
             'E': {'real': S1P, 'reph': R2P}}
ARM_WEIGHTS = {a: {d: 1 / len(p) for d in p} for a, p in ARM_POOLS.items()}
cfg, rows, MAX_EPOCHS = PROXY_SMALL, [], {}
for a, pools in ARM_POOLS.items():
    s = d2l._ProxyStream(pools, ARM_WEIGHTS[a], TOKENS, cfg.seq_len,
                         cfg.batch, 0, None, max_epochs=10**6)
    assert s.steps * cfg.batch * cfg.seq_len == TOKENS  # equal budgets
    MAX_EPOCHS[a] = math.ceil(max(s.epochs.values()) - 1e-9)
    assert MAX_EPOCHS[a] <= 2 * EPOCHS, f'{a}: a pool is far too short'
    for d, P in pools.items():
        n = len(P.ids)
        rows.append(dict(arm=a, arm_is=ARM_DESC[a], pool=d,
                         unique_tokens=n, windows=s.windows[s.names.index(d)],
                         epochs=s.epochs[d],
                         effective=float(d2l.effective_tokens(n, s.epochs[
                             d]))))
ARM_BUILD = pd.DataFrame(rows)
steps = TOKENS // (cfg.batch * cfg.seq_len)
say(f'{TAG} {TOKENS:,} trained tokens per arm ({steps} steps of '
    f'{cfg.batch} x {cfg.seq_len}):')
print(ARM_BUILD.round(3).to_string(index=False))
assert abs(ARM_BUILD.epochs[0] - EPOCHS) < 0.01  # A reads S1 eight times
```

All arms train on 16,777,216 tokens. A reads S1 exactly eight times, C reads
the shorter rewrites 8.7 times, and B and E read rewrites 4.4 times beside
four passes over S1. Counted by the law, B and E hold about 15.5 million
effective tokens against A's 13.9 million. That is the upper bound of
[Eq. 20.5.1](#eq_lm_synth_bounds), since the table counts rewrites as if they were
fresh text.

Each arm trains with three data-order seeds. The recipe is that of
[Section 20.4](#sec_lm_data_mixtures), with its peak learning rate and a cosine
schedule, and with two changes. The model is the wider proxy of 8.1 million
parameters, 6.3 million of them in its embedding table. And the warmup lasts
10% of the steps instead of 2%, because at the learning rate chosen in that
section the wider model trains less steadily with only five warmup steps.
The warmup was fixed before any arm was compared, all five arms share it,
and exercise [Warmup and seed spread](#ex_lm_synth-warmup) measures what it changes. Each run is
evaluated in bits per byte on two sets, the held-out real documents of the
pool and the rewrites of the same documents, at a quarter, half, three
quarters and the end of training. A normal build reads the registered runs
and retrains the first million tokens of arm A as a live check; training all
fifteen runs (`D2L_RERUN=synth-arms`) takes ten to fifteen minutes on one
GPU.

<a id="synthetic-data-arms-run" name="synthetic-data-arms-run"></a>

```python
%%tab pytorch
with open(d2l.lm_artifact('lm-mix-runs-t1-v1')) as f:
    LR = json.load(f)['lr_choice']['chosen']
CFG = PROXY_SMALL._replace(lr=LR)
EVAL_SETS = {'real': VAL, 'reph': POOL['val_reph']}
BYTE_LEN = d2l.token_byte_lengths(TOK)
CONFIG = json.loads(json.dumps(dict(
    proxy=CFG._asdict(), tokens=TOKENS, U=U, val_U=VAL_U, seeds=SEEDS,
    eval_at=EVAL_AT, log_every=LOG_EVERY, weights=ARM_WEIGHTS,
    max_epochs=MAX_EPOCHS, lr_from='lm-mix-runs-t1-v1',
    fresh='chunks of the web pool, EOS per chunk')))
CORPUS_SHA = {k: v['sha256'] for k, v in CORPUS[1].items()}

def run_arm(arm, seed, **kw):
    return d2l.train_proxy_lm(
        ARM_POOLS[arm], ARM_WEIGHTS[arm], TOKENS, CFG, seed=seed,
        eval_sets=EVAL_SETS, log_every=LOG_EVERY,
        max_epochs=MAX_EPOCHS[arm], eval_at=EVAL_AT, byte_lengths=BYTE_LEN,
        **kw)

if 'synth-arms' in RERUN:
    assert judged(JUDGE_PART, judge_pairs(CORPUS[2])), (
        'the results hold the verdicts on this corpus: reph-judge first')
    assert COSMO_ROWS is not None
    runs, t0 = [], time.time()
    for arm in ARM_POOLS:
        for seed in SEEDS:
            out = run_arm(arm, seed)
            runs.append(dict(run_id=f'{arm}-s{seed}', arm=arm, seed=seed,
                             **out))
            say(f'{arm}-s{seed}: real {out["final"]["real"]["bpb"]:.4f}, '
                f'rephrased {out["final"]["reph"]["bpb"]:.4f} bits per '
                f'byte, {out["throughput"]:,.0f} tokens/s, '
                f'{(time.time() - t0) / 60:.1f} min in all')
    res = dict(schema='d2l-synth-results/1', tier=TIER, config=CONFIG,
               corpus=CORPUS_SHA, pools=dict(web=WEB.meta['sha256'],
                                             val=VAL.meta['sha256']),
               runs=runs, judge=JUDGE_PART, cosmopedia=COSMO_ROWS,
               environment=dict(torch=torch.__version__, device=(
                   torch.cuda.get_device_name() if torch.cuda.is_available()
                   else 'cpu')))
    d2l.lm_save_rerun(ARTIFACTS['synth-arms'][1],
                      lambda p: write_json(p, res))
RES_PATH = d2l.lm_artifact(RES_KEY, ARTIFACTS['synth-arms'][1]
                           if 'synth-arms' in RERUN else None)
with open(RES_PATH) as f:
    RESULTS = json.load(f)
assert RESULTS['config'] == CONFIG, 'the runs had another configuration'
assert RESULTS['corpus'] == CORPUS_SHA and RESULTS['pools'] == dict(
    web=WEB.meta['sha256'], val=VAL.meta['sha256'])
assert judged(RESULTS['judge'], judge_pairs(CORPUS[2]))
REC = {r['run_id']: r for r in RESULTS['runs']}
assert list(REC) == [f'{a}-s{s}' for a in ARM_POOLS for s in SEEDS]
if GPU and not RERUN:
    live = run_arm('A', 0, stop_tokens=LIVE_TOKENS)
    logged = {s: l for s, _, l, _ in REC['A-s0']['log']}
    diff = max(abs(l - logged[s]) for s, _, l, _ in live['log'])
    say(TAG, f'arm A, seed 0, steps {LOG_EVERY}-{live["log"][-1][0]}: '
        f'largest difference from the registered losses {diff:.4f} nats '
        '(bf16; tolerance 0.02)')
    assert diff <= 0.02
else:
    say('live check skipped:', 'no GPU' if not GPU else
        'this run regenerates')
```

#### Real and Rephrased Validation <a id="subsec_lm_synth_results" name="subsec_lm_synth_results"></a>

The live check matches the registered losses to within 0.001 nats. A
difference between two arms counts only if all three seed-paired
differences have the same sign and their mean exceeds twice the pooled
standard deviation of the seeds, estimated from all fifteen runs with ten
degrees of freedom. Otherwise we write "no difference detected at this
scale". The plot below shows the three runs of each arm and their mean on
both validation sets, with a band of two standard deviations around arm A,
and in its third panel the real-validation curves of A, B and D with the
boundaries of A's epochs.

<a id="synthetic-data-arms-analysis" name="synthetic-data-arms-analysis"></a>

```python
%%tab pytorch
ARMS = list(ARM_POOLS)
BPB = {v: {a: np.array([REC[f'{a}-s{s}']['final'][v]['bpb'] for s in SEEDS])
           for a in ARMS} for v in EVAL_SETS}
SIGMA = {v: math.sqrt(np.mean([b[a].var(ddof=1) for a in ARMS]))
         for v, b in BPB.items()}  # pooled within-arm seed SD, 10 df

def verdict(x, y, v):
    """Seed-paired y - x on validation set v, and whether it is real."""
    d = BPB[v][y] - BPB[v][x]
    real = len(set(np.sign(d))) == 1 and abs(d.mean()) > 2 * SIGMA[v]
    return d, real

rows = []  # (x, y, validation set, claim, the sign of y - x it claims)
for x, y, v, claim, sign in (
        ('A', 'B', 'real', 'C3: B beats A', -1),
        ('C', 'B', 'real', 'C3b: B beats C', -1),
        ('B', 'E', 'real', 'C5: E beats B', -1),
        ('A', 'C', 'real', 'C4: C loses to A', 1),
        ('A', 'C', 'reph', 'C4: C wins on rewrites', -1)):
    d, real = verdict(x, y, v)
    rows.append(dict(claim=claim, difference=f'{y} - {x}', val=v,
                     diffs=np.round(d, 4).tolist(), mean=d.mean(),
                     real=real, holds=real and np.sign(d.mean()) == sign))
VERDICTS = pd.DataFrame(rows)
say(TAG, 'pooled seed SD of bits per byte: real '
    f'{SIGMA["real"]:.4f}, rephrased {SIGMA["reph"]:.4f} (10 df)')
print(VERDICTS.round(4).to_string(index=False))
for _, r in VERDICTS.iterrows():
    say(f'  {r.claim}: ' + ('holds' if r.holds else
                            'no difference detected at this scale'
                            if not r.real else 'the opposite holds'))
best = min(ARMS, key=lambda a: BPB['real'][a].mean())
say('lowest real-validation bits per byte: arm', best, '(D, fresh text, '
    'is the reference bound)' if best == 'D' else
    '(not D: a bug to look for, not a result)')
assert best == 'D' or RERUN, 'D is not best on real validation: a bug'
fig, axes = d2l.plt.subplots(1, 3, figsize=(11, 3))
for ax, v, name in zip(axes, EVAL_SETS, ('real validation',
                                         'rephrased validation')):
    m = [BPB[v][a].mean() for a in ARMS]
    d2l.plot_intervals(ARMS, {'mean': (m, m, m)}, 'arm',
                       f'{name}, bits per byte', axes=ax,
                       reference=BPB[v]['A'].mean(), marks={'seeds': (
                           '.', {'mean': (np.repeat(np.arange(len(ARMS)),
                                                    len(SEEDS)),
                                          np.concatenate([BPB[v][a] for a
                                                          in ARMS]))})})
    ax.axhspan(BPB[v]['A'].mean() - 2 * SIGMA[v],
               BPB[v]['A'].mean() + 2 * SIGMA[v], color='0.85', zorder=0)
curve = lambda a: np.mean([[e['domains']['real']['bpb'] for e in REC[
    f'{a}-s{s}']['evals']] for s in SEEDS], 0)
x = [e['tokens'] for e in REC['A-s0']['evals']]
d2l.plot(x, [curve(a) for a in 'ABD'], 'tokens',
         'real validation, bits per byte', legend=[
             f'{a}: {ARM_DESC[a]}' for a in 'ABD'], axes=axes[2])
per_step = CFG.batch * CFG.seq_len
for s in REC['A-s0']['epoch_starts']['real'][1:]:  # A's repeats begin
    axes[2].axvline(s * per_step, color='black', linestyle=':', linewidth=1)
fig.tight_layout()
ARM_TABLE = pd.DataFrame([dict(  # tokens in millions
    arm=a, unique_M=ARM_BUILD[ARM_BUILD.arm == a].unique_tokens.sum() / 1e6,
    effective_M=ARM_BUILD[ARM_BUILD.arm == a].effective.sum() / 1e6,
    real=BPB['real'][a].mean(), real_seeds=np.round(BPB['real'][a], 4)
    .tolist(), reph=BPB['reph'][a].mean(),
    reph_seeds=np.round(BPB['reph'][a], 4).tolist()) for a in ARMS])
say(TAG, 'bits per byte (mean and the three seeds; arms as above):')
print(ARM_TABLE.round(4).to_string(index=False))
```

The seeds agree closely, to about 0.007 bits per byte on both sets, so
differences above 0.014 are resolved. Read the first panel first. At T1
scale (8.1M-parameter proxies, $2^{24}$ tokens), fresh text is best, as it
must be: arm D is lower than A by about 0.03. Arm B is not lower than A at
all. The mean difference is 0.002, and the seeds disagree on its sign: no
difference detected at this scale. The rewrites of the same chunks added
nothing measurable. A null result was what the bound made likely, but even
its best case, a little over half of D's gain, would have been near the edge
of what three seeds resolve, and we did not see it.

The rewrites alone are a different matter. At T1 scale (8.1M-parameter
proxies, $2^{24}$ tokens), arm C loses to A on real validation by about 0.07
bits per byte, and on rephrased validation it wins by about 0.06. The second
panel shows the reversal: on rewrites every arm beats A, those that read
rewrites (B, C and E) by more than fresh text does, and C most of all. Recall from
[Section 3.6](08_chapter_linear-classification-02-environment-and-distribution-shift.md#sec_environment-and-distribution-shift) that a model trained on
samples of one distribution and tested on another is subject to
distribution shift. Training on a generator's output moves the training
distribution toward the generator's: a model that has read the rephraser's
style finds that style easy, and a model that has read nothing else is worse
at the web. Had we evaluated only on rewrites, C would be the best arm in
the table. This is the second half of WRAP's explanation at work: style
that matches the evaluation helps the evaluation, whatever it does for
other text.

Mixing repairs most of the damage. At T1 scale (8.1M-parameter proxies,
$2^{24}$ tokens), B beats C on real validation by about 0.06, in every seed.
Arm E, new information in rephrased form, ends below B in the table but by
less than the threshold: no difference detected at this scale.

Did rephrasing behave as WRAP reports? On the kind of text where WRAP
measured, it did. Arm B gains on rephrased validation, text in a style other
than the source's, where it beats A by about 0.05 bits per byte, more than
fresh text does. WRAP's perplexity result is likewise reported on text other
than its C4 source, subsets of the Pile, and its own explanation, that the
rewrites' styles are closer to the evaluation text, predicts this pattern.
On held-out text of the source distribution, where WRAP made no claim, the
rewrites of the same chunks added nothing measurable. There was also little
to gain at our scale: the bound allows 12% more effective tokens, and the
curves of A and B in the third panel lie on top of each other from the first
evaluation to the last, while D pulls away. Whether rewrites help more on a
noisier source than FineWeb-Edu, the first half of WRAP's explanation, this
comparison does not test. What carries over to any scale is the protocol: equal tokens, both
validation sets, a noise threshold fixed in advance and a bound computed
before the runs. A claim that synthetic data helps should come with all
four.

### Recursive Training and Collapse <a id="subsec_lm_synth_collapse" name="subsec_lm_synth_collapse"></a>

So far a generator trained on human text wrote data for a model that also
read human text. As generated text spreads over the web, future crawls will
contain the output of earlier models, and future models will learn from it.
Shumailov and colleagues (2023) asked what happens when this repeats, each
model trained on the output of its predecessor, and called the result the
curse of recursion. The rare events of the original distribution vanish
first, and the models converge to something narrower than the data they
started from.

The smallest model of the process is a Gaussian. Generation 0 is the true
distribution $\mathcal{N}(\mu, \sigma^2)$. Fit $t$ draws $n$ points from fit
$t - 1$ and estimates their mean $\hat\mu\_t$ and variance $\hat\sigma\_t^2$
by maximum likelihood. In *replace* mode it uses only those $n$ points; in
*accumulate* mode it uses all points drawn so far. With $q = (n - 1)/n$, the
two modes give

$$
\begin{aligned}
\textrm{replace:}\quad & \mathbb{E}[\hat\sigma\_T^2] = q^T \sigma^2, \qquad \mathrm{Var}(\hat\mu\_T) = \sigma^2 (1 - q^T),\\
\textrm{accumulate:}\quad & \mathrm{Var}(\hat\mu\_T) \approx \frac{\sigma^2}{n} \sum\_{t=1}^{T} \frac{1}{t^2} \lt  \frac{\pi^2}{6}\\,\frac{\sigma^2}{n}.
\end{aligned}
$$

<p align="right">(20.5.2)</p>

<a id="eq_lm_synth_collapse" name="eq_lm_synth_collapse"></a>

The derivation takes three steps. First, the maximum-likelihood variance of
$n$ points is biased low by the factor $q$,
$\mathbb{E}[\hat\sigma\_t^2 \mid \hat\sigma\_{t-1}^2] = q\\, \hat\sigma\_{t-1}^2$,
and the factors multiply over the generations. Second, the mean takes a
random step at each generation,
$\hat\mu\_t = \hat\mu\_{t-1} + \hat\sigma\_{t-1} z\_t / \sqrt{n}$ with $z\_t$
standard normal and independent of the past, so its variance is the sum of
the step variances, $\sum\_{t=1}^{T} q^{t-1} \sigma^2 / n = \sigma^2 (1 - q^T)$.
Third, under accumulation the $n$ new points are only a share $1/t$ of the
$nt$ points behind fit $t$, so the step shrinks to
$\hat\sigma\_{t-1} z\_t / (t \sqrt{n})$; with $\hat\sigma\_{t-1} \approx \sigma$
the step variances $\sigma^2 / (n t^2)$ have a finite sum.

The formulas describe two different fates. Under replacement the fitted
spread shrinks by 1% per generation for $n = 100$ while the mean wanders, so
after many generations the model is a narrow distribution around a point
drawn at random from the original one. Under accumulation the mean stays
within the error of the first fit, and the spread stays near the truth. The
simulator below fits by maximum likelihood exactly as described.

<a id="synthetic-data-collapse-def" name="synthetic-data-collapse-def"></a>

```python
%%tab pytorch
#@save
def collapse_sim(n, generations, mode='replace', reps=1000, seed=0, mu=0.0,
                 sigma=1.0):
    """The Gaussian refit: generation 0 is N(mu, sigma^2); fit t (t >= 1)
    fits (mu, sigma^2) by maximum likelihood to the n points just sampled
    from fit t - 1 ('replace') or to all points sampled so far
    ('accumulate'). Returns, per generation 0..generations over reps
    repetitions, the mean of mu_t, its variance var_mu, the mean of
    sigma_t^2 and the Monte-Carlo standard errors se_var_mu, se_sigma2."""
    if mode not in ('replace', 'accumulate'):
        raise ValueError(f'unknown mode {mode!r}')
    rng = np.random.default_rng(seed)
    M, S = np.zeros((generations + 1, reps)), np.zeros((generations + 1,
                                                        reps))
    M[0], S[0] = mu, sigma**2
    total = np.zeros(reps), np.zeros(reps), 0  # sum, sum of squares, count
    for t in range(1, generations + 1):
        x = rng.normal(M[t - 1][:, None], np.sqrt(S[t - 1])[:, None],
                       (reps, n))
        s1, s2, k = x.sum(1), (x**2).sum(1), n
        if mode == 'accumulate':
            total = total[0] + s1, total[1] + s2, total[2] + n
            s1, s2, k = total
        M[t] = s1 / k
        S[t] = np.maximum(s2 / k - M[t]**2, 0)
    dev = M - M.mean(1, keepdims=True)
    var = (dev**2).mean(1) * reps / (reps - 1)
    m4 = (dev**4).mean(1)
    return dict(mean=M.mean(1), var_mu=var, mean_sigma2=S.mean(1),
                se_var_mu=np.sqrt(np.maximum(m4 - var**2, 0) / reps),
                se_sigma2=S.std(1, ddof=1) / math.sqrt(reps))
```

We check the closed forms at $n = 100$ over 20 generations and 1,000
repetitions, and then move to text. The discrete toy takes 200,000 words of
the web pool and fits a bigram model over the 20,000 most frequent words
plus a token for all others. Each generation samples a corpus of the same
size from the fitted model and refits, on that corpus alone (replace) or on
all corpora so far (accumulate). We track the word types that the fitted
model can still emit, and what happens to the rarest tenth of the original
types: how many survive and how much probability they hold.

<a id="synthetic-data-collapse" name="synthetic-data-collapse"></a>

```python
%%tab pytorch
n, T, reps = 100, 20, 1000
SIM = {mode: d2l.collapse_sim(n, T, mode, reps, seed=0)
       for mode in ('replace', 'accumulate')}
q, t = (n - 1) / n, np.arange(T + 1)
r, acc = SIM['replace'], SIM['accumulate']
z_s = abs(r['mean_sigma2'][T] - q**T) / r['se_sigma2'][T]
z_m = abs(r['var_mu'][T] - (1 - q**T)) / r['se_var_mu'][T]
partial = np.r_[0, np.cumsum(1 / np.arange(1, T + 1)**2)] / n
bound = math.pi**2 / 6 / n
assert z_s < 3 and z_m < 3
assert acc['var_mu'][T] < bound + 3 * acc['se_var_mu'][T]
say(f'replace, T = {T}: E[sigma^2] {r["mean_sigma2"][T]:.4f} (closed form '
    f'q^T = {q**T:.4f}, {z_s:.1f} SE), Var(mu) {r["var_mu"][T]:.4f} '
    f'(1 - q^T = {1 - q**T:.4f}, {z_m:.1f} SE)')
say(f'accumulate, T = {T}: E[sigma^2] {acc["mean_sigma2"][T]:.4f}, '
    f'Var(mu) {acc["var_mu"][T]:.5f} (sum of 1/t^2 over n: '
    f'{partial[T]:.5f}; the bound pi^2 / (6n) = {bound:.5f})')

def corpus_words(n_words):
    words = []
    for _, ids in DOCS:
        words += d2l.shingles(TOK.decode(ids), 1)
        if len(words) >= n_words:
            return words[:n_words]

WORDS = corpus_words(200_000)
counts = collections.Counter(WORDS)
VOCAB = {w: i for i, (w, _) in enumerate(counts.most_common(20_000))}
V = len(VOCAB) + 1  # the last id is <unk>
seq0 = np.array([VOCAB.get(w, V - 1) for w in WORDS])
freq0 = np.bincount(seq0, minlength=V)[:V - 1]
TAIL = np.argsort(freq0, kind='stable')[:len(freq0) // 10]  # rarest 10%

def bigram_counts(seq):
    return sparse.csr_matrix((np.ones(len(seq) - 1), (seq[:-1], seq[1:])),
                             shape=(V, V))

def sample_bigram(C, uni, size, rng, length=200):
    """size words from the bigram counts C: chains of length words, each
    started from the unigram counts uni (also used after a dead end)."""
    C = C.tocsr()
    cum, start = np.cumsum(C.data), np.r_[0.0, np.cumsum(C.data)][C.indptr]
    rows = np.asarray(C.sum(1)).ravel()
    p_uni = uni / uni.sum()
    w = rng.choice(V, size // length, p=p_uni)
    out = [w]
    for _ in range(length - 1):
        dead = rows[w] == 0
        j = np.searchsorted(cum, start[w[~dead]] + rng.random(
            (~dead).sum()) * rows[w[~dead]], side='right')
        w = w.copy()
        w[~dead] = C.indices[j]
        w[dead] = rng.choice(V, dead.sum(), p=p_uni)
        out.append(w)
    return np.stack(out, 1).ravel()

TOY = {}
for mode in ('replace', 'accumulate'):
    rng, seq = np.random.default_rng(0), seq0
    C, uni = bigram_counts(seq0), np.bincount(seq0, minlength=V).astype(float)
    stats = []
    for g in range(11):  # the model fitted at generation g
        stats.append(dict(generation=g, types=int((uni[:-1] > 0).sum()),
                          tail_alive=(uni[TAIL] > 0).mean(),
                          tail_mass=uni[TAIL].sum() / uni.sum()))
        seq = sample_bigram(C, uni, len(seq0), rng)
        c, u = bigram_counts(seq), np.bincount(seq, minlength=V)
        C, uni = (c, u.astype(float)) if mode == 'replace' else (C + c,
                                                                 uni + u)
    TOY[mode] = pd.DataFrame(stats)
say(f'bigram toy: {len(WORDS):,} words, {V - 1:,} types plus <unk>; the '
    f'rarest 10% ({len(TAIL):,} types) hold '
    f'{np.isin(seq0, TAIL).mean():.2%} of the words. Per generation: types '
    'the model can still emit, the share of the rarest types still among '
    'them, and their probability mass:')
print(pd.concat({m: d.set_index('generation') for m, d in TOY.items()},
                axis=1).iloc[[0, 1, 2, 5, 10]].round(5).to_string())
fig, axes = d2l.plt.subplots(1, 2, figsize=(10, 3.6))
g = t[1:]  # the fitted generations (Var(mu) is 0 at generation 0)
d2l.plot(g, [r['mean_sigma2'][1:], q**g, acc['mean_sigma2'][1:],
             r['var_mu'][1:], 1 - q**g, acc['var_mu'][1:]], 'generation',
         'variance', fmts=('C0-', 'C0:', 'C1-', 'C2-', 'C2:', 'C3-'),
         yscale='log', axes=axes[0])
axes[0].axhline(bound, color='black', linestyle='--', linewidth=0.8)
axes[0].legend([r'$E[\hat\sigma^2]$, replace', '$q^t$',
                r'$E[\hat\sigma^2]$, accumulate', r'Var$(\hat\mu)$, replace',
                '$1 - q^t$', r'Var$(\hat\mu)$, accumulate',
                r'$\pi^2 / (6n)$'], loc='upper center', ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.22))
d2l.plot(TOY['replace'].generation, [TOY[m].types for m in TOY],
         'generation', 'word types the model emits', legend=list(TOY),
         axes=axes[1])
fig.tight_layout()
```

The closed forms hold. After 20 generations of replacement the mean fitted
variance is 0.80 against $q^{20} = 0.82$, and the variance of the mean is
0.17 against 0.18, both within two Monte-Carlo standard errors. Under
accumulation the variance of the mean is 0.0157, below the bound
$\pi^2/(6n) \approx 0.0164$, and the fitted variance stays at 0.99.

The bigram model loses words. Under replacement it can emit 16,001 of its
20,000 types after one generation, 10,238 after five and 7,655 after ten;
under accumulation all 20,000 remain. The rarest tenth are 2,000 words that
occur exactly once, 1% of the 200,000. A word seen once appears in a
resampled corpus of the same size about once on average, and with
probability about $e^{-1}$ not at all. A type that is not drawn gets count
zero, and the refitted model can never emit it again. The survival after one
generation, 62%, is close to $1 - e^{-1} \approx 0.63$, and after ten
generations 17% of these words remain. Curiously, their total probability
does not shrink: it stays near 1%, because the survivors inherit the counts
of the lost. The tail is lost type by type, not as a falling share.

The toy shows a mechanism under a stated protocol, in which every
generation learns only from the previous model's output, with no fresh data
and no filter. Real pipelines keep real data, as accumulation does, and they
filter what they generate. Gerstgrasser and colleagues (2024) prove for
linear models that accumulating data keeps the test error bounded however
many generations pass, and find the same in experiments with language
models. The collapse is therefore not a forecast for the field. It is a
forecast for one practice, replacing real data with generated data again
and again, which nobody should follow.

### Licences and Disclosure <a id="subsec_lm_synth_rights" name="subsec_lm_synth_rights"></a>

Who may train on generated text? The question has two halves. A rewrite does
not shed the licence of its source. Our rewrites of FineWeb-Edu remain
FineWeb-Edu text under ODC-By and, as the FineWeb-Edu card says, also subject
to Common Crawl's terms of use. And the generator has terms of its own.
Qwen3.5-2B is released under Apache-2.0, which places no condition on its
outputs, so our corpus carries the source's attribution and the generator's
name. Other licences do set conditions. The Llama 3 licence, for example,
asks that a model trained with the help of Llama outputs carry "Llama" at
the start of its name, and the card of Nemotron-CC-v2 warns that models
trained on it may be subject to the terms of the Qwen and DeepSeek models
that wrote parts of it. Hosted models add a second document. As
[Section 18.7](24_chapter_lm-01-pretrained.md#sec_lm_api) found, the licence of the weights can permit training
on outputs while the terms of the service that ran them forbid it, so both
are read before an API model writes a single training example. These
statements describe licences and are not legal advice; the legal status of
model outputs is unsettled in several jurisdictions.

The practical rule is to record everything needed to answer the question
later. The manifest stage `rephrase` holds the generator and its revision,
the hash of the prompt, the sampling settings and seed, the documents and
chunks of each split, the flags and the drops with their reasons, and hashes
of the input and output texts. The dataset card states the synthetic share
in one line.

<a id="synthetic-data-manifest" name="synthetic-data-manifest"></a>

```python
%%tab pytorch
_, meta, rows = CORPUS
MAN = d2l.CorpusManifest(TAR_KEY)
read = {c['doc_id'] for v in SPLITS.values() for c in v}  # source documents
MAN.add_source('fineweb-edu', 'hf://datasets/HuggingFaceFW/fineweb-edu/'
               'sample/10BT', revision=WEB.meta['revision'],
               license='odc-by', n_docs=len(read),
               bytes=sum(meta[f'{NAMES[s, "src"]}.bin']['n_bytes_nfc']
                         for s in SPLITS))
kept = rows[rows.kept]
fl = flags(kept)
gen = json.loads(rows[list(GEN_ID)].iloc[0].to_json())  # as recorded
assert all((rows[k] == v).all() for k, v in gen.items())  # one generation
MAN.add_stage(
    'rephrase', dict(generator=f'{gen["model_id"]}@{gen["model_revision"]}',
                     **{k: gen[k] for k in GEN_ID if k not in (
                         'model_id', 'model_revision')},
                     splits={s: dict(documents=N_DOCS[s],
                                     chunks=len(SPLITS[s])) for s in SPLITS},
                     flags={k: int(fl[k].sum()) for k in fl},
                     flag_thresholds=FLAGS, drop_len_ratio=LEN_RATIO,
                     order='length'),
    n_in=len(rows), n_out=len(kept),
    drops={k: int((rows['drop'] == k).sum()) for k in ('length',
                                                        'len_ratio')},
    in_hash=d2l.docs_hash(list(zip(rows.chunk_id, rows.src_text))),
    out_hash=d2l.docs_hash(list(zip(kept.chunk_id, kept.out_text))),
    impl='d2l.rephrase_docs', tokens_out=sum(
        meta[f'{NAMES[s, "reph"]}.bin']['n_tokens'] for s in SPLITS))
print(json.dumps(MAN.stages[-1], indent=1, sort_keys=True))
synth = sum(m['n_tokens'] for m in meta.values() if m['kind'] == 'reph')
share = synth / sum(m['n_tokens'] for m in meta.values())
print(MAN.to_card())  # a Markdown table: printed unwrapped
say(f'Contains synthetic text: {share:.0%} of its tokens were written by '
  f'{REPHRASER} from the FineWeb-Edu sources above.')
```

Of the archive's tokens, 48% were written by the model, the rewrites of the
three splits beside their sources. The card carries that number so that
anyone who trains on the data knows it. The same checks return in
[Instruction Data](24_chapter_lm-07-finetuning.md#sec_lm_instruction_data), where a model writes the instructions and
answers for post-training and generated text becomes the main ingredient
rather than a supplement. For pretraining one question stays open at our
scale: whether a stronger rephraser, or a style that adds structure rather
than polish, turns the null result of arm B on real text into a gain.

### Summary <a id="summary-5" name="summary-5"></a>

Language models can rewrite existing documents or write new ones from a
seed, and both kinds of text now enter pretraining at the scale of whole
crawls. Rewrites have to be checked. Cheap string measures catch lost
numbers and near-copies. A strict judge model finds the added claims they
miss, and by its reading about 70% of the rewrites of a
two-billion-parameter model add one. The two checks see different failures,
losses and additions. At one temperature, conditioning the prompt on format
and audience raised distinct 4-grams from about 0.76 to 0.995. At T1 scale
(8.1M-parameter proxies, $2^{24}$ tokens), rewrites mixed with their own
source changed nothing measurable on real text, within the 12% that the law
of repeated data allowed, and helped on rewritten text. Rewrites alone made
the model better on rewrites and worse on real text, so a claim about
synthetic data needs both validation sets. Training each generation only on
the previous model's output loses variance and rare words, and accumulating
real data prevents it. The rights to generated text follow both its source
and its generator.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_lm_synth-flags" name="ex_lm_synth-flags"></a>**Two flagged rewrites.** One rewrite has copy rate 0.95 and number
   fidelity 1.0; another has copy rate 0.05 and number fidelity 0.5.
    1. Is either of them good training data? What would you check before
       deciding?
    1. Write a rewrite of the opening's chunk that scores copy rate below
       0.3 and number fidelity 1.0 and is still wrong. Which of this
       section's checks would catch it?

1. <a id="ex_lm_synth-corpus" name="ex_lm_synth-corpus"></a>[code] **The corpus keeps its promises.** Using only the registered
   archive, check that no rewrite contains a thinking tag, that every row
   whose `finish` is `length` or whose length ratio lies outside
   $[0.5, 1.5]$ is marked as dropped and is absent from the token files, and
   that the token files decode to the kept texts. Which of these properties
   would a change of chat template break first?

1. <a id="ex_lm_synth-budget" name="ex_lm_synth-budget"></a>**The rephrasing budget.** A generator of $N\_g$ parameters rewrites a
   chunk of $L$ tokens into about $L$ tokens, and a student of $N\_s$
   parameters trains on the rewrite.
    1. Count the forward FLOPs of the generation (the prefill of the prompt
       and the decoding of the reply, at about $2N\_g$ per token each) and the
       training FLOPs of one pass over the rewrite (about $6N\_s$ per token).
       At which ratio $N\_g / N\_s$ do the two costs match?
    1. Evaluate the ratio for this section (Qwen3.5-2B, about 1.9 billion
       parameters in its language model, and the 8.1-million-parameter
       proxy) and for a 1.7-billion-parameter generator writing data for a
       student of 8 billion parameters trained for several epochs.
    1. Decoding is limited by memory bandwidth, not arithmetic
       ([Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)). Does that make FLOPs an underestimate or an
       overestimate of the generation's cost in GPU time?

1. <a id="ex_lm_synth-collapse-rate" name="ex_lm_synth-collapse-rate"></a>**How fast replacement collapses.** In replace mode with $n$ points per
   generation:
    1. Show that $\log \hat\sigma\_t^2$ is a random walk whose steps have
       negative mean, and conclude that
       $P(\hat\sigma\_T^2 \lt  \epsilon \sigma^2) \to 1$ as $T \to \infty$ for
       every $\epsilon \gt  0$.
    1. Find the number of generations after which
       $\mathbb{E}[\hat\sigma\_T^2] = \sigma^2/2$ for $n = 100$, and compare
       it with the median of $\hat\sigma\_T^2$ in a simulation (extend
       `collapse_sim` to return it). Why do the two differ?
    1. Show that $\mathrm{Var}(\hat\mu\_T) \to \sigma^2$. What is the
       limiting model, and how much does it know about the original
       distribution?

1. <a id="ex_lm_synth-temperature" name="ex_lm_synth-temperature"></a>[code] **Temperature and diversity.** Rewrite the 60 live chunks in the
   encyclopedia style at temperatures 0.3, 0.7 and 1.0. Before running,
   predict how distinct 4-grams across the rewrites, the near-duplicate rate
   among them and number fidelity will move. Measure all three. Is there a
   temperature that raises diversity without lowering fidelity, and how does
   the gain compare with the prompt conditioning of
   [Generating from Seeds](#subsec_lm_synth_seeds)?

1. <a id="ex_lm_synth-omissions" name="ex_lm_synth-omissions"></a>[code] **Omissions.** The judge asks only whether a rewrite adds a claim.
   Write a second prompt that asks whether the rewrite leaves out a fact of
   the source, run it on the same 60 pairs, and tabulate it against the
   number check and against the first verdict. Do omissions or additions
   explain more of the lost numbers?

1. <a id="ex_lm_synth-stronger" name="ex_lm_synth-stronger"></a>[code] **A stronger rephraser.** Rewrite S1 with `Qwen/Qwen3.5-4B` instead
   of Qwen3.5-2B, keeping prompt, sampling and filters. Before running,
   predict whether the copy rate, the number fidelity and the difference
   between arms B and A will change. Then measure the fidelity statistics and
   train arm B on the new rewrites with the three seeds. Compare with the
   original B by the section's rule and say what a null result would mean
   here.

1. <a id="ex_lm_synth-room" name="ex_lm_synth-room"></a>[code] **Room to gain.** Arm B of this section could gain at most 11.9% in
   effective tokens over A. Keep the budget of $2^{24}$ tokens, but let A read
   a source of $U = 2^{19}$ tokens 32 times and B read that source and its
   rewrites 16 times each.
    1. Compute both sides of [Eq. 20.5.1](#eq_lm_synth_bounds) for this design. How
       much more room does B have?
    1. Run A, B and D at this size with three seeds each, and apply
       the section's rule on both validation sets. Before running, predict
       which of the differences it will resolve.
    1. A smaller source read more often also costs A more. Which of the two
       designs answers the question of the opening better, and why?

1. <a id="ex_lm_synth-warmup" name="ex_lm_synth-warmup"></a>[code] **Warmup and seed spread.** The arms warm up over 10% of their
   steps; the proxies of [Section 20.4](#sec_lm_data_mixtures) warm up over 2%.
   Train arm A with both warmups at the same peak learning rate, three seeds
   each, and compare the standard deviation of the final real-validation
   bits per byte. Plot the training losses of the first 40 steps. Where does
   the difference come from, and how small a difference between two arms
   could the section's rule resolve under each warmup?

1. <a id="ex_lm_synth-fresh" name="ex_lm_synth-fresh"></a>[code] **Fresh data against collapse.** Extend `collapse_sim` so that a
   fraction $\phi$ of the $n$ points of each generation is drawn from the
   true distribution and the rest from the previous fit, in replace mode.
   Find the smallest $\phi$ for which $\mathbb{E}[\hat\sigma\_T^2]$ stays
   above $0.9\\,\sigma^2$ for all $T$, first by simulation and then from the
   recursion for the expected variance. Do the same for the bigram toy, and
   find the fraction at which the rarest tenth of the types stops
   disappearing. Are the two fractions alike, and should they be?

## Tokenizers at Scale <a id="sec_lm_tokenizers" name="sec_lm_tokenizers"></a>

<!-- For maintainers. Plan: docs/llm/language_models_part_plan.md, "3.6
Tokenizers at Scale"; blueprint docs/llm/blueprints/ch03_data.md, section
3.6. The reference tokenizer and the shard format (tab_lm_tok_shard_format)
are one-way doors that the next chapter reads; chapter spec part 1.6 is
normative. Rights: Belebele (CC BY-SA 4.0) is downloaded from its pinned
commit and never re-hosted; the slice and the shards are FineWeb-2 and
FineWeb-Edu text (ODC-By). Every sentence that quotes a small-LM or
extension result says that it is at T1 scale. Extension recipe: author
ruling R4 (2026-11-20); open for the author: the body-rate rule (the
largest rate at which the control stays within 1% of its start) was chosen
after the probe's grid. fig_lm_unigram_viterbi waits for its generator. -->

Every model in this part reads text through a tokenizer, and so far we have
taken the tokenizer as given. [Section 8.2](13_chapter_recurrent-neural-networks.md#sec_text-sequence) built one, a
byte-level BPE, and noticed in passing that it treats languages unequally:
GPT-2's tokenizer spent about seven tokens on a Greek word where an English
word needed one. That looked like a curiosity of an old tokenizer. It is
more than that, because a language model counts everything in tokens. A
language that needs three times the tokens for the same text costs three
times the compute to train on and to serve, and fits a third as much into
the context window. Below, the same passages in ten languages go through
four released tokenizers, and under all but the newest of them the Hindi
version of a passage needs several times the tokens of the English one.

Recall how that tokenizer works. Byte-level BPE starts from the 256 byte
values, so that any string can be encoded, and repeatedly merges the most
frequent adjacent pair of symbols into a new symbol until the vocabulary is
full (Sennrich et al., 2015; Radford et al., 2019). A regular
expression first cuts the text into words, numbers and punctuation, so that
no merge crosses those boundaries, and a few special tokens such as
`<|endoftext|>` are reserved outside the merges.
[Fertility, Digits, and Glitch Tokens](13_chapter_recurrent-neural-networks.md#subsec_fertility-digits-glitch) measured what this does to
different scripts and to numbers.

This section asks four questions that the builders of a model must answer
before its first training step. Is merging the only way to build a
vocabulary? It is not: the unigram model gives every piece a probability
and segments text by maximizing it. What does the text a tokenizer is
trained on do to each language? How large should the vocabulary be? The
answer is a question of compute, with a short derivation. And can a trained
model's vocabulary be changed afterwards? At the end we freeze the
tokenizer that the rest of this part uses and write the token files that
the next chapter trains on. A tokenizer is the one component of a language
model that cannot be changed cheaply once a model has been trained on it,
so these choices deserve more thought than they usually get.

<a id="tokenizers-imports" name="tokenizers-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="tokenizers-extras" name="tokenizers-extras"></a>

```python
%%tab pytorch
import collections
import copy
import gzip
import hashlib
import itertools
import json
import os
import shutil
import tempfile
import textwrap
import time
import unicodedata
import warnings
import pandas as pd
import regex
import sentencepiece as spm
import tiktoken
import transformers
from scipy.interpolate import PchipInterpolator
from torch.utils.checkpoint import checkpoint
```

Most of this section runs on a CPU. Two experiments need a GPU: six small
language models that compare tokenizers, and eight runs that extend the
vocabulary of a released model. A normal build reads their registered
results, checks that they match this build's tokenizers, text and
configuration, and repeats part of each. Both are small, at what this
chapter calls T1 scale, and the cell below prints what that means.

<a id="tokenizers-config" name="tokenizers-config"></a>

```python
%%tab pytorch
LANGS = ('eng_Latn', 'deu_Latn', 'rus_Cyrl', 'arb_Arab', 'hin_Deva',
         'cmn_Hani', 'jpn_Jpan', 'tha_Thai', 'swh_Latn', 'kor_Hang')
BELEBELE = {l: 'zho_Hans' if l == 'cmn_Hani' else l for l in LANGS}
V_SMALL = 16_384            # the small tokenizers' vocabulary
ALPHAS = (1.0, 0.3, 0.0)     # language weighting of tokenizer text
TOK_PROXY = d2l.ProxyCfg(num_hiddens=256, num_heads=4, num_blks=4,
                         seq_len=512, vocab_size=V_SMALL)
SEEDS, LOG_EVERY, LIVE_TOKENS = (0, 1), 4, 2**19
LM_EPOCHS = 1.0              # passes of each small LM over its 45 MB
EXT_MODEL, N_NEW = 'Qwen/Qwen3-0.6B-Base', 4_096
EXT_TRAIN = dict(embed_steps=50, embed_lr=3e-3, lr=1e-5, warmup=10,
                 steps=150, batch=8, micro_batch=4, seq_len=1024,
                 eval_at=(0, 25, 50, 100, 150), seeds=(0, 1),
                 loss_chunk=1024, final_lr_frac=0.1, curve_docs=100,
                 pool_tokens=2**22)
N_TOK_DOCS, R2_VOCAB = 80_000, 32_768  # the reference tokenizer
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'tok-lm': ('lm-data-tok-results-v1', 'tok-lm.json'),
    'tok-extend': ('lm-data-tok-results-v1', 'tok-extend.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
GPU = torch.cuda.is_available()
assert GPU or not RERUN, 'the regenerations train on a GPU'
assert GPU or not os.environ.get('CUDA_VISIBLE_DEVICES'), (
    'a GPU slot without CUDA: the small CPU path must not be captured')
SMALL = not GPU  # the CPU path: step-0 diagnostics on fewer texts
DEVICE = d2l.try_gpu()
N_EXT = (dict(hindi=8, passages=24, english=8, contexts=4, ctx_len=256)
         if SMALL else dict(hindi=500, passages=488, english=200,
                            contexts=200, ctx_len=1024))
RERUN_DIR = os.path.join('..', 'data', 'lm', 'rerun')

def say(*args, sep=' '):
    """print, each line wrapped to the page's 100 columns."""
    print('\n'.join(l if len(l) <= 100 else textwrap.fill(
        l, 100, subsequent_indent='    ', break_long_words=False,
        break_on_hyphens=False) for l in sep.join(map(str, args)).split('\n')))

with torch.device('meta'):
    N_PARAMS = d2l.num_params(d2l._proxy_model(TOK_PROXY))
TIER_LM = f'{N_PARAMS / 1e6:.1f}M-parameter LMs, one epoch over 45 MB'
TIER_EXT = (f'{EXT_MODEL.split("/")[1]}, {EXT_TRAIN["steps"]} steps of '
            f'{EXT_TRAIN["batch"]} x {EXT_TRAIN["seq_len"]:,} tokens')
TIER = f'at T1 scale ({TIER_LM}; {TIER_EXT})'  # registered with the runs
TIER_LM, TIER_EXT = (f'at T1 scale ({t})' for t in (TIER_LM, TIER_EXT))
say(f'small-LM comparison and extension {TIER.replace(" scale", "")}')
say(f'GPU={GPU}, SMALL={SMALL}, regenerating:',
    ', '.join(sorted(RERUN)) or 'none')
```

The parallel passages are those of the Belebele reading-comprehension
benchmark (CC BY-SA 4.0), downloaded from a pinned commit and never
re-hosted. The ten-language slice is FineWeb-2 text for nine languages and
FineWeb-Edu text for English (Penedo et al., 2024), both
ODC-By: about 4.5 MB of training text per language with a tenth held out,
plus 30,500 Hindi documents for the extension experiment. The reference
tokenizer and its shards were built once by `tools/build_r2_shards.py`;
this notebook reads and checks them. The results of both GPU experiments
sit in one registered file, `lm-data-tok-results-v1`.

<a id="tokenizers-data-hub" name="tokenizers-data-hub"></a>

```python
%%tab pytorch
#@save
d2l.DATA_HUB['belebele-eng_Latn'] = (  # FLORES passages, CC BY-SA 4.0
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/eng_Latn.jsonl',
    '39c6796587fef3057a50ff60ecfa3d99c65ada99')
d2l.DATA_HUB['belebele-deu_Latn'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/deu_Latn.jsonl',
    '2492011aa4718237cfaf71256150acb453184401')
d2l.DATA_HUB['belebele-rus_Cyrl'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/rus_Cyrl.jsonl',
    '9c17bbd2594ec9ea831ad887587a4a401f80c48d')
d2l.DATA_HUB['belebele-arb_Arab'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/arb_Arab.jsonl',
    'd409a6fda63a97566583558886f0414c8edd152a')
d2l.DATA_HUB['belebele-hin_Deva'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/hin_Deva.jsonl',
    'e7017e822412dd49ef24f24419bc3e2e45175285')
d2l.DATA_HUB['belebele-zho_Hans'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/zho_Hans.jsonl',
    'f7da1fed3c0c6d7e43a324bf8739231f2b346b6e')
d2l.DATA_HUB['belebele-jpn_Jpan'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/jpn_Jpan.jsonl',
    '2a3755b2eaea864e066f4414c3f64e0a53cca41a')
d2l.DATA_HUB['belebele-tha_Thai'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/tha_Thai.jsonl',
    '4aae5d586fe29db59bf12bfcbc9b75e816ca4380')
d2l.DATA_HUB['belebele-swh_Latn'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/swh_Latn.jsonl',
    '1c327092d52031a5d7dfffe5b7419e0f2f584bc8')
d2l.DATA_HUB['belebele-kor_Hang'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/kor_Hang.jsonl',
    '17fa36b78cef39784d497a7cf40caf678e83c955')
d2l.DATA_HUB['lm-data-fw2-slice-v1'] = (  # FineWeb-2, FineWeb-Edu: ODC-By
    d2l.LM_DATA_URL + 'lm-data-fw2-slice-v1.tar',
    '80ddb29c077df2fa73fb85f45197e32459ba4f56')
d2l.DATA_HUB['lm-r2-tokenizer-v1'] = (  # the reference tokenizer
    d2l.LM_DATA_URL + 'lm-r2-tokenizer-v1.json',
    '4e8dbe43379e205000c68cbec6798278761a38cd')
d2l.DATA_HUB['lm-fwedu-val-v1'] = (  # FineWeb-Edu validation shard: ODC-By
    d2l.LM_DATA_URL + 'lm-fwedu-val-v1.tar',
    '2675d35e9e0fb6a8e5b287c3928f5c014a8a34ab')
d2l.DATA_HUB['lm-fwedu-shards-100m-v1'] = (  # train-00000: ODC-By
    d2l.LM_DATA_URL + 'lm-fwedu-shards-100m-v1.tar',
    '66992765074d705d749c304b54f06fe5586f0c0f')
d2l.DATA_HUB['lm-fwedu-manifest-4b-v1'] = (  # 40 shards under fwedu-r2-v1/
    d2l.LM_DATA_URL + 'lm-fwedu-manifest-4b-v1.json',
    '2d97947273a7df83f494ad20bbb561bfbd2b336c')
d2l.DATA_HUB['lm-data-tok-results-v1'] = (  # small LMs and extension runs
    d2l.LM_DATA_URL + 'lm-data-tok-results-v1.json',
    'b0eb51e54b42e5273dc9b17ba416f9f998531548')

SLICE_KEY, RES_KEY = 'lm-data-fw2-slice-v1', 'lm-data-tok-results-v1'
R2_KEYS = ('lm-r2-tokenizer-v1', 'lm-fwedu-val-v1',
           'lm-fwedu-shards-100m-v1', 'lm-fwedu-manifest-4b-v1')
for name, keys in (('this section', (SLICE_KEY, RES_KEY) + R2_KEYS),
                   ('upstream', ('lm-mix-runs-t1-v1',))):
    say(f'{name}: registered', ', '.join(
        k for k in keys if k in d2l.DATA_HUB) or 'none', '| pending:',
        ', '.join(k for k in keys if k not in d2l.DATA_HUB) or 'none')

def open_tar(key):
    """The folder of a registered tar, extracted afresh whenever the
    registered sha1 differs from the one stamped at the last extraction."""
    path = d2l.download_keyed(key)
    root = os.path.join(os.path.dirname(path), 'files')
    stamp, old = os.path.join(root, '.sha1'), None
    if os.path.exists(stamp):
        with open(stamp) as f:
            old = f.read()
    if old != d2l.DATA_HUB[key][1]:
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(root)
        d2l.extract(path, root)
        with open(stamp, 'w') as f:
            f.write(d2l.DATA_HUB[key][1])
    return root

def write_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, sort_keys=True, ensure_ascii=False)

ROOT = open_tar(SLICE_KEY)
SLICE = pd.read_parquet(os.path.join(ROOT, 'slice.parquet'))
HINDI = pd.read_parquet(os.path.join(ROOT, 'hindi.parquet'))
with open(os.path.join(ROOT, 'meta.json')) as f:
    SLICE_META = json.load(f)
TRAIN, HELD = ({l: SLICE[(SLICE.lang == l) & (SLICE.part == p)].text.tolist()
                for l in LANGS} for p in ('train', 'heldout'))
assert all(t == unicodedata.normalize('NFC', t) for t in SLICE.text)
RESULTS = None  # the registered results of both regenerations
if RES_KEY in d2l.DATA_HUB:
    with open(d2l.lm_artifact(RES_KEY), encoding='utf-8') as f:
        RESULTS = json.load(f)
assert RESULTS is not None or RERUN in (set(), set(ARTIFACTS)), (
    'the first generation makes both parts in one run (D2L_RERUN=1); a '
    'single part reads the other one from the registered results')
print(pd.DataFrame({
    'train docs': {l: len(TRAIN[l]) for l in LANGS},
    'train MB': {l: sum(len(t.encode()) for t in TRAIN[l]) / 1e6
                 for l in LANGS},
    'held-out docs': {l: len(HELD[l]) for l in LANGS}}).round(2))
print('Hindi extension documents:', HINDI.part.value_counts().to_dict())
```

[Fertility, Digits, and Glitch Tokens](13_chapter_recurrent-neural-networks.md#subsec_fertility-digits-glitch) measured a tokenizer's *fertility*
as tokens per word. Words are a poor unit across languages: Thai and
Chinese put no spaces between them, and a German compound is a single
word. Parallel text lets us do without them. Petrov and colleagues (2023)
define the *tokenization premium* of a language as the number of tokens
its version of a set of passages needs, divided by the number the English
version needs. The passages say the same thing, so a premium of 2 means
twice the compute and twice the context for the same content.
`fertility_table` also reports bytes per token and the share of tokens
that are single bytes of a multi-byte character. Such a token means that
the tokenizer had no piece for the character at all and spelled it out.

<a id="tokenizers-fertility-def" name="tokenizers-fertility-def"></a>

```python
%%tab pytorch
#@save
def fertility_table(encoders, parallel, ref='eng_Latn'):
    """Per encoder and language: passages, UTF-8 bytes, tokens, bytes per
    token, tokens per passage, the share of byte-fallback tokens and the
    premium, the tokens a language needs over the tokens ref needs for
    translations of the same passages. encoders maps a name to encode(str)
    -> ids, or to (encode, fallback_ids); parallel maps a language to its
    passages, aligned across languages."""
    rows = []
    for name, enc in encoders.items():
        enc, fallback = enc if isinstance(enc, tuple) else (enc, ())
        fallback = set(fallback)
        for lang, passages in parallel.items():
            ids = [enc(p) for p in passages]
            n = sum(map(len, ids))
            n_bytes = sum(len(p.encode('utf-8')) for p in passages)
            rows.append(dict(
                encoder=name, lang=lang, passages=len(passages),
                bytes=n_bytes, tokens=n, bytes_per_token=n_bytes / n,
                tokens_per_passage=n / len(passages),
                fallback_share=sum(i in fallback for x in ids for i in x)
                / n))
    df = pd.DataFrame(rows)
    ref_tokens = df[df.lang == ref].set_index('encoder').tokens
    df['premium'] = df.tokens / df.encoder.map(ref_tokens)
    return df
```

We compare four released tokenizers: GPT-2's (2019) and `o200k_base`
(OpenAI's tokenizer of 2024), both through `tiktoken`, and those of Qwen3
and Qwen3.5, the model family this part of the book uses, loaded from
pinned revisions. The text is Belebele's 488 distinct passages in each of
the ten languages. (Belebele calls simplified Chinese `zho_Hans`;
FineWeb-2 calls it `cmn_Hani`.)

<a id="tokenizers-opening" name="tokenizers-opening"></a>

```python
%%tab pytorch
def belebele(lang):
    """The distinct passages of a Belebele language by link (a passage's
    link is the same in every language)."""
    with open(d2l.download_keyed('belebele-' + BELEBELE[lang]),
              encoding='utf-8') as f:
        return {r['link']: r['flores_passage'] for r in map(json.loads, f)}

def hf_tokenizer(model_id):
    return transformers.AutoTokenizer.from_pretrained(
        model_id, revision=d2l.HF_REVISIONS[model_id])

def encoder(tok):
    """(encode, fallback ids) of any tokenizer the section uses; special
    strings in a text stay text."""
    if hasattr(tok, 'encode_as_ids'):  # SentencePiece
        return tok.encode, d2l._fallback_ids(tok)
    return (lambda s: d2l._doc_token_ids(tok, [s])[0],
            d2l._fallback_ids(tok))

by_link = {lang: belebele(lang) for lang in LANGS}
LINKS = sorted(by_link['eng_Latn'])
assert all(sorted(p) == LINKS for p in by_link.values())
BELE = {lang: [p[k] for k in LINKS] for lang, p in by_link.items()}
RELEASED = {'GPT-2': tiktoken.get_encoding('gpt2'),
            'o200k_base': tiktoken.get_encoding('o200k_base'),
            'Qwen3': hf_tokenizer('Qwen/Qwen3-0.6B-Base'),
            'Qwen3.5': hf_tokenizer('Qwen/Qwen3.5-0.8B-Base')}
FERT = d2l.fertility_table({k: encoder(t) for k, t in RELEASED.items()},
                           BELE)
say(f'{len(LINKS)} passages per language')
say(FERT.pivot(index='lang', columns='encoder', values='premium')
    .loc[list(LANGS)].round(2))
say(FERT.pivot(index='lang', columns='encoder', values='bytes_per_token')
    .loc[list(LANGS)].round(2))
say(FERT.pivot(index='lang', columns='encoder', values='fallback_share')
    .loc[list(LANGS)].round(3))
PREM = FERT.set_index(['encoder', 'lang']).premium
# C1: English-centred tokenizers charge non-Latin scripts several times
assert min(PREM['GPT-2', l] for l in ('hin_Deva', 'tha_Thai')) > 3
assert PREM['Qwen3.5', 'hin_Deva'] < PREM['Qwen3', 'hin_Deva']
say(f"Hindi premium: Qwen3 {PREM['Qwen3', 'hin_Deva']:.1f}, "
    f"Qwen3.5 {PREM['Qwen3.5', 'hin_Deva']:.1f}")
```

GPT-2's tokenizer needs more than seven times English's tokens for Hindi
and nine times for Thai, and almost half of its Hindi tokens are lone
bytes. Qwen3's tokenizer, three times larger, brings Thai down to 2.6 but
leaves Hindi at 4.5, and a quarter of its Hindi tokens are still pieces of
a character. Qwen3.5's tokenizer halves the Hindi premium again, to 2.0.
Notice that Qwen3.5 reads *more* bytes per Hindi token (6.1) than per
English token (4.8) and still needs twice as many tokens. The reason is
the encoding: a Devanagari character takes three bytes in UTF-8 and a
Latin letter one, so the Hindi version of the passages is about 2.6 times
as long in bytes as the English. Part of every premium belongs to UTF-8,
and no tokenizer removes it without pieces of many bytes.

### The Unigram Model <a id="subsec_lm_tok_unigram" name="subsec_lm_tok_unigram"></a>

BPE builds its vocabulary by a sequence of decisions: merge the most
frequent pair, then the next most frequent, and so on. Encoding replays
these decisions in the order they were made, so the segmentation of a word
is whatever the merge order produces. Nothing ever compares two
segmentations of the same word and asks which one is better. The *unigram
model* of Kudo (2018) asks exactly that. It gives each piece $x$ of
the vocabulary a probability $p(x)$, treats the pieces of a segmentation as
independent draws, and prefers the most probable segmentation. Training
chooses the vocabulary and the probabilities to make the corpus likely.

Let us make this precise. A segmentation $\mathbf{s} = (x\_1, \ldots, x\_k)$
of a word $w$ has probability $P(\mathbf{s}) = \prod\_{m=1}^k p(x\_m)$, and
the word has probability $P(w) = \sum\_{\mathbf{s}} P(\mathbf{s})$, summed
over all its segmentations. There can be exponentially many, but they have
a simple structure. Write the word's characters at positions $0$ to $n$
and draw an edge from $i$ to $j$ whenever the substring $w\_{i:j}$ is a
piece. This is the word's *lattice*. Every path from $0$ to $n$ is a
segmentation, and its probability is the product of the edge
probabilities along it. For the word *sports* (written `▁sports`, with
SentencePiece's mark of a word start) the lattice of a trained vocabulary
contains the paths `▁s|port|s` and `▁sp|ort|s`, among others.

Sums over all paths of a lattice are computed by dynamic programming. The
forward sum $f\_j$ collects the probability of every path from $0$ to $j$,
and the backward sum $g\_i$ that of every path from $i$ to $n$:

$$
f\_0 = 1, \quad f\_j = \sum\_{i \lt  j} f\_i\\, p(w\_{i:j}), \qquad
g\_n = 1, \quad g\_i = \sum\_{j \gt  i} p(w\_{i:j})\\, g\_j,
$$

where a term is zero when $w\_{i:j}$ is not a piece. Then $P(w) = f\_n$, and
the probability that a segmentation of $w$ uses the edge from $i$ to $j$
is the share of all paths through it, $f\_i\\, p(w\_{i:j})\\, g\_j / P(w)$.

Training maximizes the log-likelihood of a corpus in which word $w$ occurs
$c\_w$ times, $\sum\_w c\_w \log P(w)$. The segmentations are hidden, so we
use expectation-maximization. The E-step computes the expected number of
times $N\_x$ that piece $x$ is used, summing the edge probabilities over
every edge labelled $x$ in every word. The M-step chooses new probabilities
that maximize $\sum\_x N\_x \log p(x)$ subject to $\sum\_x p(x) = 1$. With a
Lagrange multiplier $\lambda$, setting the derivative of
$\sum\_x N\_x \log p(x) - \lambda (\sum\_x p(x) - 1)$ to zero gives
$N\_x / p(x) = \lambda$, so the probabilities are the expected counts,
normalized:

$$
N\_x = \sum\_w c\_w \sum\_{(i, j):\\, w\_{i:j} = x}
\frac{f\_i\\, p(w\_{i:j})\\, g\_j}{P(w)},
\qquad
p\_{\textrm{new}}(x) = \frac{N\_x}{\sum\_y N\_y}.
$$

<p align="right">(20.6.1)</p>

<a id="eq_lm_tok_em" name="eq_lm_tok_em"></a>

In words, each piece gets the probability of being used, averaged over all
the ways the corpus could have been cut. Each round of EM never lowers the
likelihood; the exercises ask you to show it.

Three more operations complete the model. *Viterbi segmentation* replaces
the sum in the forward recursion by a maximum and remembers which edge won,
which gives the most probable path in time proportional to the word's
length times the longest piece; this is `d2l.viterbi_segment`. *Pruning*
shrinks the vocabulary, which EM alone never does. Training starts from
every character and the 100,000 most frequent substrings, runs two rounds
of EM, and then removes the pieces whose removal costs the least
likelihood: a piece's loss is how often the Viterbi segmentations use it
times how much less probable its best segmentation without it is. Keeping
80% per round until the target size is reached, with every single
character kept so that each word stays segmentable, is the procedure of
`d2l.UnigramTokenizer`. Finally, because the model is probabilistic, it can
*sample* segmentations, drawing $\mathbf{s}$ with probability proportional
to $P(\mathbf{s})^{\beta}$ by running the forward recursion on
$p(x)^{\beta}$ and then drawing edges backwards from $n$. At $\beta = 0$
all segmentations are equally likely, and as $\beta \to \infty$ the sample
becomes the Viterbi path. Kudo trained translation models on a fresh
sample each time a sentence was read, so that the model sees many
segmentations of each word and cannot rely on any one of them. He called
this *subword regularization*. (The code calls $\beta$ `alpha`, Kudo's
name for it.)

<!-- Figure pending (write step CODE REQUEST): ![The segmentation lattice of one word: positions are nodes, pieces are edges labelled with their log-probabilities, and the Viterbi path is highlighted.](img/mdl-lm-data-unigram-viterbi.svg) :label:`fig_lm_unigram_viterbi`, generated by tools/gen_mdl_lm_data_figures.py; the prose describes the lattice in words until it exists. -->

<a id="tokenizers-viterbi-def" name="tokenizers-viterbi-def"></a>

```python
%%tab pytorch
#@save
def _unigram_lattice(s, logp, max_len):
    """Edges (i, j, piece) of the segmentation lattice of s, by start i:
    s[i:j] is a piece of logp."""
    return [(i, j, s[i:j]) for i in range(len(s))
            for j in range(i + 1, min(len(s), i + max_len) + 1)
            if s[i:j] in logp]

#@save
def _unigram_fb(s, logp, max_len):
    """log P(s), summed over all segmentations of s, and each piece's
    posterior expected count in s (forward-backward on the lattice)."""
    n, edges = len(s), _unigram_lattice(s, logp, max_len)
    fwd, bwd = [-math.inf] * (n + 1), [-math.inf] * (n + 1)
    fwd[0] = bwd[n] = 0.0
    for i, j, x in edges:  # by start: fwd[i] is complete when read
        fwd[j] = d2l._logaddexp(fwd[j], fwd[i] + logp[x])
    for i, j, x in reversed(edges):  # by start, descending
        bwd[i] = d2l._logaddexp(bwd[i], logp[x] + bwd[j])
    counts = collections.Counter()
    for i, j, x in edges:
        counts[x] += math.exp(fwd[i] + logp[x] + bwd[j] - fwd[n])
    return fwd[n], counts

#@save
def viterbi_segment(text, logp, max_len, *, unk=None):
    """The most probable segmentation of text into pieces of logp (piece
    -> log-probability) of at most max_len characters; ties go to fewer
    pieces. With unk, a character that is no piece is a piece of
    log-probability unk (SentencePiece's rule for unknown characters)."""
    n = len(text)
    best, back = [(-math.inf, 0)] * (n + 1), [0] * (n + 1)
    best[0] = (0.0, 0)  # (log-probability, minus the number of pieces)
    for j in range(1, n + 1):
        for i in range(max(0, j - max_len), j):
            lp = logp.get(text[i:j], unk if j == i + 1 else None)
            if lp is not None and best[i][0] > -math.inf:
                cand = (best[i][0] + lp, best[i][1] - 1)
                if cand > best[j]:
                    best[j], back[j] = cand, i
    if best[n][0] == -math.inf:
        raise ValueError(f'no segmentation of {text!r}')
    out, j = [], n
    while j > 0:
        out.append(text[back[j]:j])
        j = back[j]
    return out[::-1]

#@save
def _unigram_sample(s, logp, max_len, alpha, rng):
    """A segmentation of s drawn with probability proportional to
    P(segmentation)^alpha: forward filtering, then backward sampling."""
    fwd, into = [-math.inf] * (len(s) + 1), collections.defaultdict(list)
    fwd[0] = 0.0
    for i, j, x in _unigram_lattice(s, logp, max_len):
        fwd[j] = d2l._logaddexp(fwd[j], fwd[i] + alpha * logp[x])
        into[j].append((i, x))
    out, j = [], len(s)
    while j > 0:
        w = np.array([fwd[i] + alpha * logp[x] for i, x in into[j]])
        p = np.exp(w - w.max())
        i, x = into[j][rng.choice(len(w), p=p / p.sum())]
        out.append(x)
        j = i
    return out[::-1]

#@save
class UnigramTokenizer:
    """A unigram language model over pieces (Kudo 2018), trained by EM
    with pruning: seed the vocabulary with every character and the
    seed_size most frequent substrings (scored by count times length),
    then alternate em_iters EM steps with keeping prune_frac of the pieces
    until vocab_size remain. Words are split at whitespace and marked by a
    leading U+2581, as SentencePiece marks them."""
    def __init__(self, vocab_size, seed_size=100_000, em_iters=2,
                 prune_frac=0.8, max_piece_len=12):
        self.vocab_size, self.seed_size = vocab_size, seed_size
        self.em_iters, self.prune_frac = em_iters, prune_frac
        self.max_len, self.pieces, self.history = max_piece_len, {}, []

    @staticmethod
    def _words(sentences):
        return collections.Counter('▁' + w for s in sentences
                                   for w in s.split())

    def _em_step(self, words, logp):
        """E: expected piece counts under logp; M: probabilities
        proportional to them. Returns the new log-probabilities and the
        corpus log-likelihood under the old ones."""
        counts, loglik = collections.Counter(), 0.0
        for w, c in words.items():
            logz, cw = d2l._unigram_fb(w, logp, self.max_len)
            loglik += c * logz
            for x, v in cw.items():
                counts[x] += c * v
        for x in logp:  # a character stays a piece, however rare
            if len(x) == 1 and counts[x] <= 0:
                counts[x] = 1e-6
        log_total = math.log(sum(counts.values()))
        return ({x: math.log(counts[x]) - log_total for x in logp
                 if counts[x] > 0}, loglik)

    def _prune(self, words, logp, keep):
        """The keep pieces whose removal costs the most likelihood: a
        piece's loss is its count in the Viterbi segmentations times what
        its log-probability gains over the best segmentation of its own
        string without it. Characters are always kept."""
        freq = collections.Counter()
        for w, c in words.items():
            for x in d2l.viterbi_segment(w, logp, self.max_len):
                freq[x] += c
        loss, others = {}, dict(logp)
        for x, lp in logp.items():
            if len(x) > 1:
                del others[x]
                alt = d2l.viterbi_segment(x, others, self.max_len)
                loss[x] = freq[x] * (lp - sum(others[a] for a in alt))
                others[x] = lp
        chars = [x for x in logp if len(x) == 1]
        ranked = sorted(loss, key=lambda x: (-loss[x], x))
        kept = set(chars) | set(ranked[:max(keep - len(chars), 0)])
        return {x: lp for x, lp in logp.items() if x in kept}

    def train(self, sentences):
        words = self._words(sentences)
        subs, chars = collections.Counter(), collections.Counter()
        for w, c in words.items():
            for i in range(len(w)):
                chars[w[i]] += c
                for j in range(i + 2, min(len(w), i + self.max_len) + 1):
                    subs[w[i:j]] += c
        seed = sorted(subs, key=lambda x: (-subs[x] * len(x), x))
        seed = {x: subs[x] * len(x) for x in seed[:self.seed_size]}
        seed.update(chars)
        total = sum(seed.values())
        logp = {x: math.log(v / total) for x, v in seed.items()}
        while True:
            for _ in range(self.em_iters):
                logp, loglik = self._em_step(words, logp)
                self.history.append((len(logp), loglik))
            if len(logp) <= self.vocab_size:
                break
            logp = self._prune(words, logp, max(
                self.vocab_size, int(len(logp) * self.prune_frac)))
        self.pieces = logp
        return self

    def encode(self, text):
        return [x for w in text.split() for x in d2l.viterbi_segment(
            '▁' + w, self.pieces, self.max_len)]

    def encode_sample(self, text, alpha=0.2, seed=0):
        """A segmentation drawn with probability proportional to
        P(segmentation)^alpha, word by word (subword regularization)."""
        rng = np.random.default_rng(seed)
        return [x for w in text.split() for x in d2l._unigram_sample(
            '▁' + w, self.pieces, self.max_len, alpha, rng)]
```

Every step of this derivation can be checked by brute force on short
strings over the alphabet $\\{a, b, c\\}$, where all segmentations can be
listed. The cell compares the forward sum and the expected counts with
their values over the enumerated segmentations, Viterbi with the best
enumerated segmentation, each round of EM with the previous one, and the
frequencies of sampled segmentations with their probabilities.

<a id="tokenizers-em-checks" name="tokenizers-em-checks"></a>

```python
%%tab pytorch
def segmentations(s, logp, max_len):
    """Every segmentation of s into pieces of logp (brute force)."""
    if not s:
        yield []
        return
    for j in range(1, min(max_len, len(s)) + 1):
        if s[:j] in logp:
            for rest in segmentations(s[j:], logp, max_len):
                yield [s[:j]] + rest

def random_pieces(rng, n=12, max_len=4):
    pieces = set('abc') | {''.join(rng.choice(list('abc'), k)) for k in
                           rng.integers(2, max_len + 1, n)}
    w = rng.random(len(pieces))
    return dict(zip(sorted(pieces), np.log(w / w.sum())))

rng, err, ties = np.random.default_rng(0), 0.0, 0
for _ in range(200):  # forward-backward and Viterbi against enumeration
    logp = random_pieces(rng)
    s = ''.join(rng.choice(list('abc'), rng.integers(1, 13)))
    segs = list(segmentations(s, logp, 4))
    lps = np.array([sum(logp[x] for x in g) for g in segs])
    logz, counts = d2l._unigram_fb(s, logp, 4)
    brute = collections.Counter()
    for g, lp in zip(segs, lps):
        for x in g:
            brute[x] += math.exp(lp - np.logaddexp.reduce(lps))
    err = max(err, abs(logz - np.logaddexp.reduce(lps)),
              *(abs(brute[x] - counts[x]) for x in set(brute) | set(counts)))
    v = d2l.viterbi_segment(s, logp, 4)
    top = [len(g) for g, lp in zip(segs, lps) if lp >= lps.max() - 1e-12]
    ties += len(top) > 1
    assert ''.join(v) == s and len(v) == min(top)
    assert sum(logp[x] for x in v) >= lps.max() - 1e-12
assert err < 1e-9
say(f'forward-backward vs enumeration: max difference {err:.1e}; '
    f'Viterbi = argmax on 200 strings ({ties} with tied maxima)')

toy = [''.join(rng.choice(list('abc'), rng.integers(3, 9)))
       for _ in range(5000)]
uni = d2l.UnigramTokenizer(vocab_size=0, max_piece_len=3)
words = collections.Counter(toy)
logp = random_pieces(np.random.default_rng(1), n=20, max_len=3)
lls = []
for _ in range(6):  # EM never lowers the corpus log-likelihood
    logp, ll = uni._em_step(words, logp)
    lls.append(ll)
assert all(b >= a - 1e-9 for a, b in zip(lls, lls[1:]))
say('EM log-likelihood:', ', '.join(f'{ll:,.1f}' for ll in lls))

s, alpha = 'abcabc', 0.2  # sampled segmentations against posteriors
logp = random_pieces(np.random.default_rng(2), n=40)
segs = [tuple(g) for g in segmentations(s, logp, 4)]
w = alpha * np.array([sum(logp[x] for x in g) for g in segs])
post = dict(zip(segs, np.exp(w - np.logaddexp.reduce(w))))
draws, rng = 10_000, np.random.default_rng(0)
freq = collections.Counter(tuple(d2l._unigram_sample(s, logp, 4, alpha, rng))
                           for _ in range(draws))
z = max(abs(freq[g] / draws - p) / math.sqrt(p * (1 - p) / draws)
        for g, p in post.items())
assert z < 3
say(f'{len(segs)} segmentations of {s!r}: sampled frequencies within '
    f'{z:.1f} standard errors of their posteriors')
```

Forward-backward agrees with enumeration to rounding error, the
log-likelihood rises at every round of EM, and 10,000 samples of the seven
segmentations of `abcabc` land within 2.4 standard errors of their
probabilities. Four of the 200 random strings have two best segmentations
of equal probability; Viterbi then takes the one with fewer pieces.

Now a real vocabulary. We train `UnigramTokenizer` to 4,096 pieces on
1 MB of English from the slice, and the unigram trainer of SentencePiece,
the production implementation (Kudo and Richardson, 2018), on the same
text. Then we load SentencePiece's pieces and scores into our
`viterbi_segment` and ask whether it reproduces SentencePiece's
segmentation of 1,000 held-out lines. SentencePiece marks a word start
with ▁ (U+2581) attached to the following piece and spells a character
that has no piece by its UTF-8 bytes (`byte_fallback`); `sp_viterbi`
imitates both. The cell also lists words whose two best segmentations are
close and samples five segmentations of one sentence at $\beta = 0.2$.

<a id="tokenizers-unigram-train" name="tokenizers-unigram-train"></a>

```python
%%tab pytorch
def first_bytes(texts, n_bytes):
    """Documents in order until n_bytes UTF-8 bytes."""
    out, b = [], 0
    for t in texts:
        if b >= n_bytes:
            break
        out.append(t)
        b += len(t.encode('utf-8'))
    return out

def lines(texts):
    return [l for t in texts for l in t.split('\n') if l.strip()]

eng_1mb = first_bytes(TRAIN['eng_Latn'], 1_000_000)
held_lines = lines(HELD['eng_Latn'])[:1000]
tic = time.time()
uni = d2l.UnigramTokenizer(4096).train(lines(eng_1mb))
t_ours = time.time() - tic
tic = time.time()
sp_uni = d2l.sp_train(eng_1mb, 'unigram', 4096)
t_sp = time.time() - tic
say(f'from scratch: {len(uni.pieces):,} pieces in {t_ours:.0f} s '
    f'({len(uni.history) // uni.em_iters} rounds); SentencePiece: '
    f'{t_sp:.1f} s')

def sp_viterbi(sp, text):
    """SentencePiece's segmentation recomputed by viterbi_segment from its
    pieces and scores: spaces become U+2581 (with the dummy prefix), a
    character that is no piece is spelled by its byte pieces."""
    logp, unk = d2l._sp_pieces_scores(sp)
    s = '▁' + text.replace(' ', '▁')
    out = []
    for x in d2l.viterbi_segment(s, logp, 16, unk=unk):
        out += ([x] if x in logp else
                [f'<0x{b:02X}>' for b in x.encode('utf-8')])
    return out

same = [sp_viterbi(sp_uni, l) == sp_uni.encode(l, out_type=str)
        for l in held_lines]
say(f'viterbi_segment reproduces SentencePiece on {sum(same)} of '
    f'{len(same)} held-out lines')
for l, ok in list(zip(held_lines, same)):
    if not ok:  # the first disagreements and their cause
        a, b = sp_viterbi(sp_uni, l), sp_uni.encode(l, out_type=str)
        k = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        say('  ours', a[k:k + 4], '| SentencePiece', b[k:k + 4])
assert sum(same) >= 0.99 * len(same)  # C2

logp_sp, _ = d2l._sp_pieces_scores(sp_uni)
shared = set(uni.pieces) & set(logp_sp)
say(f'vocabulary overlap: {len(shared):,} of {len(uni.pieces):,} pieces '
    f'({len(shared) / len(uni.pieces):.0%})')
two = []  # frequent words whose two best segmentations are close
for w, _ in d2l.UnigramTokenizer._words(held_lines).most_common():
    if not 7 <= len(w) <= 13:
        continue
    segs = sorted(((sum(uni.pieces[x] for x in g), g) for g in
                   segmentations(w, uni.pieces, 12)), reverse=True)[:2]
    if len(segs) == 2 and segs[0][0] - segs[1][0] < 1.0:
        two.append((w, segs))
    if len(two) == 5:
        break
for w, segs in two:
    say(w, ' | '.join(f'{" ".join(g)} ({lp:.1f})' for lp, g in segs))
sentence = held_lines[0][:80]
say('Viterbi:', ' '.join(uni.encode(sentence)))
for seed in range(5):
    say(f'sample {seed}:', ' '.join(uni.encode_sample(sentence, 0.2, seed)))
```

Our pure-Python trainer needs about a minute where SentencePiece's C++
needs a second or two, but the model is the same: Viterbi on
SentencePiece's pieces and scores reproduces every one of its 1,000
segmentations. The two trainers agree on three quarters of their pieces
(3,067 of 4,096). They seed and prune differently, and the pieces they
disagree on are rare ones whose fate was close. The word list shows what a
probabilistic lexicon has that a merge table lacks. For *sports* the two
best paths are `▁s|port|s` and `▁sp|ort|s`, with log-probabilities $-18.5$
and $-19.3$ nats, so the first is $e^{0.8} \approx 2.2$ times as probable as
the second. At $\beta = 0.2$ the ratio shrinks to $e^{0.16} \approx 1.17$,
nearly a coin toss. That is why the sampled segmentations of the sentence,
a held-out FineWeb-Edu line (ODC-By), look so ragged: *three* stays whole
in three samples and falls apart in the other two, and even *Since* is
spelled out once. A model trained on such samples has to recognize a word
however it is cut.

Two defaults of SentencePiece change the text a model sees, and neither
says so. Its default normalization, `nmt_nfkc`, applies Unicode's
compatibility folding: ligatures become letters, superscripts become
digits, full-width forms become ASCII. That is convenient for machine
translation and wrong for a pretraining corpus, in which $x^2$ and x2 are
different things. The notebook normalizes every text to NFC itself, which
only composes accents with their letters, and tells SentencePiece to leave
the text alone. The second default, `character_coverage` of 0.9995, leaves
out of the vocabulary the rarest characters that together make up 0.05% of
the training text; byte fallback then spells them in bytes.

<a id="tokenizers-sp-pitfalls" name="tokenizers-sp-pitfalls"></a>

```python
%%tab pytorch
probe = ['ﬁnance', 'x² + y²', 'ＡＢＣ１２',
         'café', 'Ⅳ ①']
nfkc = spm.SentencePieceNormalizer(rule_name='nmt_nfkc')
say(pd.DataFrame({'text': probe,
                  'nmt_nfkc': [nfkc.normalize(s) for s in probe],
                  'changed': [nfkc.normalize(s) != s for s in probe]}))
jpn = first_bytes(TRAIN['jpn_Jpan'], 1_000_000)
rows = {}
for cov in (0.9995, 1.0):
    sp = d2l.sp_train(jpn, 'unigram', 4096, character_coverage=cov)
    fb = d2l._fallback_ids(sp)
    ids = [i for p in BELE['jpn_Jpan'] for i in sp.encode(p)]
    chars = {p for p in d2l._sp_pieces_scores(sp)[0] if len(p) == 1}
    rows[cov] = dict(single_characters=len(chars),
                     fallback_share=sum(i in fb for i in ids) / len(ids),
                     tokens=len(ids))
say(pd.DataFrame(rows).T.round(4).rename_axis('character_coverage'))
```

Four of the five probe strings change under `nmt_nfkc`; only *café*,
already composed, survives. On Japanese, full coverage keeps 2,707 single
characters as pieces and the default 2,523. The default spells more of the
Belebele text in bytes (1.35% of tokens against 0.96%) and yet needs 0.8%
fewer tokens in all, because the 184 slots freed from rare characters go
to longer pieces of common text. That is what coverage below 1 is for, and
it is a choice to make on purpose.

The unigram model and BPE produce the same kind of object, a list of
pieces, and both encode a word as a sequence of pieces. They differ in the
rule that chooses the sequence. BPE replays its merges in the order it
learned them. The unigram model picks the most probable segmentation and
can sample others. In the rest of this section the more consequential
differences are not between these two algorithms but between what any
tokenizer does to different languages.

### The Tokenization Premium <a id="subsec_lm_tok_premium" name="subsec_lm_tok_premium"></a>

A tokenizer is a compressor fitted to its training text. Frequent strings
become single pieces, and rare strings are spelled from smaller ones. A
language that is rare in that text therefore gets few pieces and many
tokens. Released tokenizers are usually trained on a sample of the model's
pretraining data, in which English dominates, so the premium of the
opening is partly a choice of training text. We can test this directly
with the temperature weighting of [Temperature Sampling and Repetition](#subsec_lm_mix_temperature),
which samples a source with $n\_i$ documents in proportion to $n\_i^\alpha$:
at $\alpha = 1$ in proportion to size, at $\alpha = 0$ uniformly. We train
three byte-level BPEs of 16,384 pieces on the ten-language slice, with the
languages weighted at $\alpha = 1$, $0.3$ and $0$ according to FineWeb-2's
document counts. FineWeb-2 has no English, so English is given German's
count, so that at $\alpha = 1$ it weighs as one large European language
among others. ([Section 20.4](#sec_lm_data_mixtures) uses FineWeb's English count
instead, about fifty times German's, which at $\alpha = 1$ would hand
English about nine tenths of the tokenizer's text.) The most heavily
weighted language contributes all of its 4.5 MB of training text and the
others proportionally less.

These three tokenizers, and the reference tokenizer later in the section,
are built with the Hugging Face `tokenizers` library, which assembles a
tokenizer from four parts: a normalizer (here NFC), a pre-tokenizer (the
split rule, then a map from bytes to printable symbols), a model (BPE) and
a decoder that undoes the byte map. The split rule, `R2_SPLIT_REGEX`, is
Qwen3's. It matches contractions, runs of letters with at most one leading
non-letter, single digits, runs of punctuation, newlines and whitespace.
`train_hf_bpe` builds this pipeline for any vocabulary size and list of
special tokens, which take the first ids.

<a id="tokenizers-bpe-def" name="tokenizers-bpe-def"></a>

```python
%%tab pytorch
#@save
R2_SPLIT_REGEX = (r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+"""
                  r"""|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)"""
                  r"""|\s+""")

#@save
def train_hf_bpe(texts, vocab_size, specials, regex=R2_SPLIT_REGEX,
                 min_frequency=2):
    """A byte-level BPE (Hugging Face tokenizers) trained on texts: NFC,
    the split regex, bytes as 256 base symbols, the special tokens first
    (ids 0, 1, ...), no BOS or EOS added on encode. Special-token strings
    inside a text are encoded as text (encode_special_tokens is set; the
    flag is not saved in tokenizer.json, so loaders set it again)."""
    from tokenizers import (Regex, Tokenizer, decoders, models, normalizers,
                            pre_tokenizers, trainers)
    tok = Tokenizer(models.BPE(dropout=None, byte_fallback=False,
                               unk_token=None))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(regex), behavior='isolated', invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False,
                                 use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=min_frequency,
        special_tokens=list(specials), show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer=trainer)
    if tok.get_vocab_size() != vocab_size:
        raise ValueError(f'trained {tok.get_vocab_size()} pieces, not '
                         f'{vocab_size}: too little text for this vocabulary')
    tok.encode_special_tokens = True
    return tok
```

<a id="tokenizers-premium" name="tokenizers-premium"></a>

```python
%%tab pytorch
SIZES = {l: SLICE_META['fw2_docs'][l] for l in LANGS if l != 'eng_Latn'}
SIZES = {'eng_Latn': SIZES['deu_Latn'], **SIZES}  # English: German's count
SCRIPTS = {'Latin': r'\p{Latin}', 'Cyrillic': r'\p{Cyrillic}',
           'Arabic': r'\p{Arabic}', 'Devanagari': r'\p{Devanagari}',
           'Han': r'\p{Han}', 'Kana': r'[\p{Hiragana}\p{Katakana}]',
           'Thai': r'\p{Thai}', 'Hangul': r'\p{Hangul}'}

def script_counts(tok):
    """Pieces per script: a piece counts for a script when every letter
    in it belongs to that script."""
    out = collections.Counter()
    for b in d2l._vocab_bytes(tok):
        try:
            letters = regex.findall(r'\p{L}', b.decode('utf-8'))
        except (AttributeError, UnicodeDecodeError):  # special, partial
            continue
        for name, rx in SCRIPTS.items():
            if letters and all(regex.fullmatch(rx, c) for c in letters):
                out[name] += 1
    return out

ALPHA_TOK, WEIGHTS, rows = {}, {}, {}
for a in ALPHAS:
    w = d2l.temperature_weights(SIZES, a)
    budget = {l: w[l] / max(w.values()) * sum(len(t.encode())
                                              for t in TRAIN[l])
              for l in LANGS}  # the most weighted language uses all of it
    texts = [t for l in LANGS for t in first_bytes(TRAIN[l], budget[l])]
    tic = time.time()
    ALPHA_TOK[a] = d2l.train_hf_bpe(texts, V_SMALL, ['<|endoftext|>'])
    WEIGHTS[a] = w
    rows[a] = dict(MB=sum(len(t.encode()) for t in texts) / 1e6,
                   seconds=time.time() - tic, **script_counts(ALPHA_TOK[a]))
say(pd.DataFrame(WEIGHTS).loc[list(LANGS)].round(4).rename(
    columns=lambda a: f'weight, alpha={a}'))
say(pd.DataFrame(rows).T.round(1).rename_axis('alpha'))
FERT_A = d2l.fertility_table(
    {f'alpha={a}': encoder(t) for a, t in ALPHA_TOK.items()}, BELE)
PREM_A = FERT_A.pivot(index='lang', columns='encoder',
                      values='premium').loc[list(LANGS)]
say(PREM_A.round(2))
for l in ('swh_Latn', 'hin_Deva', 'tha_Thai'):  # C3: the smallest corpora
    p = [PREM_A.loc[l, f'alpha={a}'] for a in ALPHAS]
    say(f'{l}: premium ' + ' -> '.join(f'{x:.2f}' for x in p) +
        (' (falls as alpha falls)' if p[0] > p[1] > p[2] else
         ' (not monotone in alpha)'))
```

Lowering $\alpha$ moves pieces to the small languages. At $\alpha = 1$
Hindi gets 0.8% of the weight and the tokenizer has 93 pieces in
Devanagari script; at $\alpha = 0$ Hindi gets a tenth of the text, the
tokenizer has 574 Devanagari pieces, and Hindi's premium falls from 2.42 to
1.77. Swahili, the smallest of the ten corpora, falls from 1.88 to 1.04,
almost English's cost. The pieces come from somewhere. The vocabulary
has a fixed size, so Russian rises from 1.30 to 1.42 as its Cyrillic
pieces drop from 2,597 to 1,269, and Chinese from 0.95 to 0.99. Weighting
divides a fixed vocabulary among languages, and every division favours
someone.

Even at $\alpha = 0$ Hindi keeps a premium of 1.77, and part of the reason
lies before BPE. In the split rule, `\p{L}+` matches letters, but Unicode
classes the vowel signs and the virama of Devanagari as combining marks,
not letters. The rule therefore cuts हिन्दी (*Hindi*) into ह|िन|्द|ी
before BPE sees it, and no merge can cross those cuts. The reference
tokenizer shares this rule, which is harmless for the English model of the
next chapter and would not be for a Hindi one. Our implementation of the
English quality rules in [Section 20.2](#sec_lm_quality_filtering) had the same
flaw: its word pattern, Python's `\w`, also skips the vowel signs, so it
cut every Hindi word into fragments and removed every Hindi document. A
word pattern that keeps the marks with their letters, `[\p{L}\p{M}]+`,
avoids both cuts.

#### Bits per Byte and the Choice of Algorithm <a id="subsec_lm_tok_bpb" name="subsec_lm_tok_bpb"></a>

Fewer tokens answer only half of the question. A tokenizer that packs more
text into each token makes each prediction harder, and a model could lose
per token what it saves in tokens. To compare tokenizers, we need a
measure of how well a model predicts the text that does not depend on how
the text was cut. Perplexity per token is not such a measure, because
longer tokens carry more surprise each. [Likelihood of Running Text](24_chapter_lm-01-pretrained.md#subsec_lm_bpb) and the
mixtures of [Section 20.4](#sec_lm_data_mixtures) used *bits per byte* instead: the
total surprisal of a text in bits divided by its length in UTF-8 bytes. If $L$ is the mean loss per token in nats and
$\bar b$ the mean number of bytes per token, then

$$
\textrm{bpb} = \frac{L}{\bar b \ln 2},
$$

<p align="right">(20.6.2)</p>

<a id="eq_lm_tok_bpb" name="eq_lm_tok_bpb"></a>

so a tokenizer with twice the bytes per token is allowed twice the loss
per token. This is the bits per character of the coding appendix
([Perplexity as a Branching Factor](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#subsec_mdl-perplexity)) with bytes in place of characters. Two
cautions come with it. Bytes must be
counted on the same normalized text for every tokenizer, because a text
before and after NFC can differ in length. And bits per byte compares
models on one language: a byte is a whole English letter but a third of a
Devanagari character, whose first two bytes are almost always the same.

The experiment holds everything fixed except the tokenizer. Three
tokenizers of 16,384 pieces are trained on the same 45 MB of ten-language
text: SentencePiece's unigram model, SentencePiece's BPE, and the
byte-level BPE trained at $\alpha = 0$ above. One small `d2l.GPT` per
tokenizer and seed then trains for one epoch over that text and is scored
per language. The models are small and the text is short, so everything
here holds at T1 scale and no further.

<a id="tokenizers-small-lms-def" name="tokenizers-small-lms-def"></a>

```python
%%tab pytorch
def fingerprint(tok):
    if hasattr(tok, 'id_to_piece'):
        return d2l._sp_fingerprint(tok)
    return hashlib.sha256(tok.to_str(pretty=False).encode()).hexdigest()

def token_ids(tok, texts):
    if hasattr(tok, 'id_to_piece'):
        return tok.encode(list(texts))
    return d2l._doc_token_ids(tok, texts)

def eos_id(tok):
    return (tok.eos_id() if hasattr(tok, 'eos_id')
            else tok.token_to_id('<|endoftext|>'))

def as_pool(tok, texts):
    """Every text's ids followed by EOS, in one uint16 array."""
    return np.array([i for ids in token_ids(tok, texts)
                     for i in ids + [eos_id(tok)]], dtype=np.uint16)

@torch.no_grad()
def doc_nll(model, docs, eos, cfg, batch=32):
    """Summed NLL (nats) of every document, scored on its own after one
    EOS of context, in windows of seq_len tokens that advance by half a
    window (each token scored once, the later ones with at least half a
    window of context)."""
    L, windows = cfg.seq_len, []
    for k, ids in enumerate(docs):
        seq, done = [eos] + list(ids), 0  # targets seq[1:done + 1] scored
        while done < len(seq) - 1:
            end = min(L if done == 0 else done + L // 2, len(seq) - 1)
            windows.append((k, seq[max(end - L, 0):end + 1], end - done))
            done = end
    windows.sort(key=lambda w: len(w[1]))
    nll, model = np.zeros(len(docs)), model.eval()
    device = next(model.parameters()).device
    for a in range(0, len(windows), batch):
        ws = windows[a:a + batch]
        T = max(len(x) for _, x, _ in ws)
        X = torch.tensor([x + [0] * (T - len(x)) for _, x, _ in ws],
                         device=device)
        lp = d2l._per_token_nll(model, X, cfg).double().cpu().numpy()
        for r, (k, x, m) in enumerate(ws):
            nll[k] += lp[r, len(x) - 1 - m:len(x) - 1].sum()
    return nll

def lm_config(lr):
    """The small-LM runs' configuration, as their results file stores it."""
    return json.loads(json.dumps(dict(
        proxy=TOK_PROXY._replace(lr=lr)._asdict(), lr_from='lm-mix-runs-t1-v1',
        seeds=SEEDS, epochs=LM_EPOCHS, log_every=LOG_EVERY,
        vocab_size=V_SMALL)))

def train_small_lm(pool, seed, lr, stop_tokens=None):
    """One small LM on a token pool: one epoch (or stop_tokens); returns
    train_proxy_lm's record, the model and its configuration."""
    cfg = TOK_PROXY._replace(lr=lr)
    per_step = cfg.batch * cfg.seq_len
    tokens = int(LM_EPOCHS * (len(pool) - 1)) // per_step * per_step
    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, 'last.pt')
        out = d2l.train_proxy_lm(
            {'slice': pool}, {'slice': 1.0}, tokens, cfg, seed=seed,
            log_every=LOG_EVERY, stop_tokens=stop_tokens, ckpt=ckpt,
            ckpt_every=10**9, device=DEVICE)
        model = d2l._proxy_model(cfg, seed).to(DEVICE)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE,
                                         weights_only=False)['model'])
    return out, model, cfg
```

First the three tokenizers. The cell trains the two SentencePiece models,
encodes the 45.7 MB of training text and the evaluation texts with all
three, and records fingerprints of the tokenizers, with which a normal
build checks that its tokenizers are those the registered runs used.

<a id="tokenizers-small-lms-data" name="tokenizers-small-lms-data"></a>

```python
%%tab pytorch
LM_TEXT = [t for l in LANGS for t in TRAIN[l]]
tic = time.time()
LM_TOKS = {'SP unigram': d2l.sp_train(LM_TEXT, 'unigram', V_SMALL),
           'SP BPE': d2l.sp_train(LM_TEXT, 'bpe', V_SMALL),
           'HF BPE': ALPHA_TOK[0.0]}
say(f'two SentencePiece models trained in {time.time() - tic:.0f} s')
POOLS = {k: as_pool(t, LM_TEXT) for k, t in LM_TOKS.items()}
EVAL_IDS = {k: {'heldout': {l: token_ids(t, HELD[l]) for l in LANGS},
                'belebele': {l: token_ids(t, BELE[l]) for l in LANGS}}
            for k, t in LM_TOKS.items()}
N_BYTES = {'heldout': {l: [len(x.encode()) for x in HELD[l]] for l in LANGS},
           'belebele': {l: [len(x.encode()) for x in BELE[l]]
                        for l in LANGS}}
TOK_INFO = {k: dict(fingerprint=fingerprint(t), train_tokens=len(POOLS[k]),
                    eos=eos_id(t), n_tokens={s: {l: [len(x) for x in v]
                                                 for l, v in d.items()}
                                             for s, d in EVAL_IDS[k].items()})
            for k, t in LM_TOKS.items()}
TEXT_HASH = d2l.docs_hash([(str(i), t) for i, t in enumerate(LM_TEXT)])
say(f'{sum(len(t.encode()) for t in LM_TEXT) / 1e6:.1f} MB of training '
    'text:', ', '.join(f'{k} {len(p):,} tokens' for k, p in POOLS.items()))
```

The three tokenizers cut the same bytes into nearly the same number of
tokens, within about 1% of each other. Each tokenizer gets one small model
per seed, for two seeds, trained for one epoch over its own tokens of the
same text, so the six models read the same bytes but not the same number of
steps (368 to 373 steps of 32,768 tokens). The recipe and the learning
rate are those of the T1 runs of [Section 20.4](#sec_lm_data_mixtures). Each model
is scored on the held-out tenth of every language and on the Belebele
passages. A normal build reads the registered runs, checks that they used
this build's tokenizers, text and configuration, and retrains the first
$2^{19}$ tokens of one run to compare its losses with the registered log.

<a id="tokenizers-small-lms" name="tokenizers-small-lms"></a>

```python
%%tab pytorch
if 'tok-lm' in RERUN:
    with open(d2l.lm_artifact('lm-mix-runs-t1-v1')) as f:
        LR = json.load(f)['lr_choice']['chosen']
    runs = []
    for name in LM_TOKS:
        for seed in SEEDS:
            out, model, cfg = train_small_lm(POOLS[name], seed, LR)
            nll = {s: {l: np.round(doc_nll(model, v, TOK_INFO[name]['eos'],
                                           cfg), 4).tolist()
                       for l, v in d.items()}
                   for s, d in EVAL_IDS[name].items()}
            runs.append(dict(
                tokenizer=name, seed=seed, nll=nll, log=out['log'],
                **{k: out[k] for k in ('steps', 'n_params', 'throughput',
                                       'peak_mem', 'seconds')}))
            say(f'{name}, seed {seed}: {out["steps"]} steps of '
                f'{cfg.batch * cfg.seq_len:,} tokens, {out["seconds"]:.0f}'
                f' s, final loss {out["log"][-1][2]:.3f}', d2l.lm_peak())
            del model
            d2l.lm_free()
    TOKLM = json.loads(json.dumps(dict(
        schema='d2l-tok-lm/1', tier=TIER, text_hash=TEXT_HASH,
        config=lm_config(LR), tokenizers=TOK_INFO, n_bytes=N_BYTES,
        runs=runs)))  # as the file will read back
    d2l.lm_save_rerun('tok-lm.json', lambda p: write_json(p, TOKLM))
elif RESULTS is None:
    raise KeyError(f'{RES_KEY} is not registered: regenerate it with '
                   'D2L_RERUN=1, upload and register it')
else:
    TOKLM = RESULTS['tok-lm']
LR = TOKLM['config']['proxy']['lr']
# The runs used this build's tokenizers, text, bytes and configuration
assert TOKLM['config'] == lm_config(LR) and TOKLM['tier'] == TIER
assert TOKLM['text_hash'] == TEXT_HASH
assert TOKLM['n_bytes'] == json.loads(json.dumps(N_BYTES))
for name, info in json.loads(json.dumps(TOK_INFO)).items():
    assert TOKLM['tokenizers'][name] == info, f'{name} differs from its run'
say(f'{len(TOKLM["runs"])} runs {TIER_LM}, learning rate {LR:g} (from '
    f'{TOKLM["config"]["lr_from"]})')
if GPU and 'tok-lm' not in RERUN:  # live check: the start of one run
    out, model, _ = train_small_lm(POOLS['HF BPE'], 0, LR,
                                   stop_tokens=LIVE_TOKENS)
    reg = {s: l for s, _, l, _ in next(
        r for r in TOKLM['runs'] if r['tokenizer'] == 'HF BPE'
        and r['seed'] == 0)['log']}
    diff = max(abs(l - reg[s]) for s, _, l, _ in out['log'] if s in reg)
    say(f'live check, HF BPE seed 0, first {LIVE_TOKENS:,} tokens: '
        f'largest loss difference {diff:.4f} nats', d2l.lm_peak())
    assert diff < 0.02
    del model
    d2l.lm_free()
```

The retrained start of the run matches the registered log well within the
tolerance of 0.02 nats.

Before comparing languages, a check of the measure itself. On 100
held-out documents the cell computes bits per byte in three ways: from
the mean loss per token and the bytes per token, as in
[Eq. 20.6.2](#eq_lm_tok_bpb); as the summed loss over the summed bytes; and as
the byte-weighted average of per-document values.

<a id="tokenizers-bpb-identity" name="tokenizers-bpb-identity"></a>

```python
%%tab pytorch
def run_of(name, seed):
    return next(r for r in TOKLM['runs']
                if r['tokenizer'] == name and r['seed'] == seed)

LN2, rows = math.log(2), {}
for name in LM_TOKS:  # 10 held-out documents per language: 100
    nll = np.concatenate([run_of(name, 0)['nll']['heldout'][l][:10]
                          for l in LANGS])
    N = np.concatenate([TOKLM['tokenizers'][name]['n_tokens']['heldout'][l]
                        [:10] for l in LANGS])
    B = np.concatenate([TOKLM['n_bytes']['heldout'][l][:10] for l in LANGS])
    L, bbar = nll.sum() / N.sum(), B.sum() / N.sum()
    ways = (L / (bbar * LN2), nll.sum() / (B.sum() * LN2),
            np.sum(B / B.sum() * nll / (B * LN2)))
    assert max(ways) - min(ways) < 1e-9
    rows[name] = dict(loss_per_token=L, perplexity=math.exp(L),
                      bytes_per_token=bbar, bpb=ways[0],
                      max_difference=max(ways) - min(ways))
say(f'100 held-out documents, seed 0 {TIER_LM}')
say(pd.DataFrame(rows).T.round(4))
```

The three agree exactly, as they must. The table also shows the pitfall.
Perplexity puts the three tokenizers at 214, 218 and 243, a spread of
more than 10%, while bits per byte puts them at 1.94, 1.94 and 1.98, and
the first two even trade places between the two measures. Per-token
perplexity compares models that share a tokenizer and nothing else.

Now the languages. The plot places each
language at its premium under each tokenizer and at the bits per byte of
the small models on its Belebele passages, with a gray line joining the
three tokenizers of one language. The tables add the range over the two
seeds, which is the noise against which differences are read: a
difference smaller than the larger of two seed ranges is not interpreted.
The average over languages is compared between tokenizers with the paired
bootstrap of [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites), which resamples the 488
passages.

<a id="tokenizers-bpb-premium" name="tokenizers-bpb-premium"></a>

```python
%%tab pytorch
def lang_bpb(name, seed, split, lang):
    nll = np.sum(run_of(name, seed)['nll'][split][lang])
    return nll / (np.sum(TOKLM['n_bytes'][split][lang]) * LN2)

TOKS = list(LM_TOKS)
tab = {}
for name in TOKS:
    n = {l: sum(TOKLM['tokenizers'][name]['n_tokens']['belebele'][l])
         for l in LANGS}
    for l in LANGS:
        b = [lang_bpb(name, s, 'belebele', l) for s in SEEDS]
        h = [lang_bpb(name, s, 'heldout', l) for s in SEEDS]
        tab[name, l] = dict(premium=n[l] / n['eng_Latn'],
                            bpb_belebele=np.mean(b), seed_range=np.ptp(b),
                            bpb_heldout=np.mean(h), heldout_range=np.ptp(h))
TAB = pd.DataFrame(tab).T.rename_axis(['tokenizer', 'lang'])
say(f'Belebele and held-out bits per byte {TIER_LM}')
WIDE = TAB.unstack(0).loc[list(LANGS)].round(3)
for part in (['premium', 'bpb_belebele', 'seed_range'],
             ['bpb_heldout', 'heldout_range']):
    say(WIDE[part].to_string())

def passage_bpb(name):
    """Per-passage bits per byte, averaged over languages and seeds."""
    B = np.array([TOKLM['n_bytes']['belebele'][l] for l in LANGS], float)
    return np.mean([np.array([run_of(name, s)['nll']['belebele'][l]
                              for l in LANGS]) / (B * LN2) for s in SEEDS],
                   axis=(0, 1))

macro = {name: passage_bpb(name) for name in TOKS}
for a, b in itertools.combinations(TOKS, 2):
    r = d2l.paired_bootstrap(macro[a], macro[b])
    say(f'macro bits per byte, {a} - {b}: {r.mean:+.4f} '
        f'[{r.ci[0]:+.4f}, {r.ci[1]:+.4f}] over {r.n} passages')
bpb = TAB.bpb_belebele.unstack(0).loc[list(LANGS)]
prem = TAB.premium.unstack(0).loc[list(LANGS)]
rng_ = TAB.seed_range.unstack(0).loc[list(LANGS)]
for l in LANGS:  # C4, per language: unigram against BPE at equal V
    d = bpb.loc[l, 'SP unigram'] - bpb.loc[l, 'SP BPE']
    noise = rng_.loc[l, ['SP unigram', 'SP BPE']].max()
    say(f'{l}: unigram - BPE {d:+.3f} bits per byte (seed range '
        f'{noise:.3f}): ' + ('not distinguished' if abs(d) <= noise
                             else 'differs'))
effect = (bpb['SP unigram'] - bpb['SP BPE']).abs() / bpb['SP BPE']
spread = prem.max() / prem.min()  # per tokenizer, across languages
say(f'unigram against BPE moves a language by at most {effect.max():.1%} '
    f'of its bits per byte ({effect.idxmax()}); under one tokenizer the '
    f'premium spans a factor of {spread.min():.2f}-{spread.max():.2f} '
    'across languages')

d2l.plot([prem[t].to_numpy() for t in TOKS] +
         [prem.loc[l].to_numpy() for l in LANGS],
         [bpb[t].to_numpy() for t in TOKS] +
         [bpb.loc[l].to_numpy() for l in LANGS],
         xlabel='premium (tokens relative to English)',
         ylabel='bits per byte (Belebele)', legend=TOKS,
         fmts=('o', 's', '^') + ('C7-',) * len(LANGS), figsize=(5, 3.5))
for l in LANGS:
    d2l.plt.gca().annotate(l[:3], (prem.loc[l].max(), bpb.loc[l].iloc[-1]),
                           xytext=(4, 0), textcoords='offset points',
                           fontsize=8)
```

At T1 scale the algorithm matters little. Unigram against BPE at the same
vocabulary size changes a language's bits per byte by at most 3.6%
(Thai), and their averages over languages differ by 0.002 bits per byte,
with an interval that barely excludes zero. Both SentencePiece models are
better than the byte-level BPE by about 0.02 bits per byte. In the plot
the lines are short. The premium, by contrast, varies a lot between
languages under every tokenizer: the most expensive language needs 1.5 to
1.8 times the tokens of the cheapest. Seven of the ten languages show a
unigram-BPE difference larger than their seed range, but these
differences are small, they go both ways, and two seeds cannot rank
tokenizers language by language. Bostrom and Durrett (2020) found the
unigram model better than BPE for pretraining BERT-sized models in English
and Japanese; our small models can neither confirm nor refute that at
their scale.

One large tokenizer effect stands out: the byte-level BPE gives Hindi a
premium of 1.77, against 1.32 for SentencePiece's BPE, and also the worst
Hindi bits per byte of the three (1.30 against 1.21, beyond the seed
range). This is the split rule again. SentencePiece does not cut inside a
word of one script, while the byte-level BPE inherits the cuts at every
vowel sign. So a tokenizer decides how many tokens a language costs far
more than how well a model predicts it, at least at this scale, and its
pre-tokenization rule can matter more than its algorithm. The vertical
order of the languages, finally, says little: Chinese sits near 3 bits
per byte and Hindi near 1.2 because their scripts spend their bytes
differently, not because one is harder to model.

### Vocabulary Size and Pre-Tokenization <a id="subsec_lm_tok_vocab" name="subsec_lm_tok_vocab"></a>

Every tokenizer so far had a vocabulary size chosen by habit: 16,384 here,
50,257 for GPT-2, 151,669 for Qwen3. Is there a better reason for a
number? The vocabulary enters a model twice. It sets the size of the
embedding matrix, $V$ rows of width $d$, which with tied embeddings is
also the output layer that computes a logit for every piece at every
position. And through the tokenizer it sets how many tokens a text
becomes. A larger $V$ makes every token more expensive and the text
shorter. That trade-off can be written down.

Training a transformer with $N$ parameters costs about $6N$ floating-point
operations per token, two for each parameter in the forward pass and four
in the backward pass. Let $A$ be the parameters outside the vocabulary
matrix. With tied embeddings the vocabulary adds $Vd$ parameters, used
once per position by the output layer (the input lookup costs nothing).
A token covers $\bar b(V)$ bytes on average, so the compute per byte of
text is

$$
C(V) = \frac{6\\,(A + Vd)}{\bar b(V)}.
$$

To find the best $V$, take logarithms and differentiate with respect to
$\log V$:

$$
\frac{d \log C}{d \log V} = \frac{Vd}{A + Vd}
- \frac{d \log \bar b}{d \log V}.
$$

The first term is the *softmax share* $s(V)$, the fraction of parameters
in the vocabulary matrix. The second is the *elasticity of compression*
$\varepsilon(V)$: by how many percent the bytes per token grow when the
vocabulary grows by one percent. The derivative is zero where the two are
equal, and if $\varepsilon$ is roughly constant near that point we can
solve for $V$:

$$
\varepsilon(V^\ast) = s(V^\ast) = \frac{V^\ast d}{A + V^\ast d},
\qquad
V^\ast = \frac{\varepsilon}{1 - \varepsilon} \cdot \frac{A}{d}.
$$

<p align="right">(20.6.3)</p>

<a id="eq_lm_tok_vstar" name="eq_lm_tok_vstar"></a>

In words, growing the vocabulary is worth it as long as the fraction of
tokens it saves exceeds the fraction of compute it adds. Since
compression gains shrink as the vocabulary grows, $\varepsilon$ falls with
$V$ while $s$ rises, and the crossing is a minimum. For a model with 24
blocks of width $d = 1{,}024$, so $A = 12 \cdot 24 \cdot 1024^2 \approx
302$ million, and $\varepsilon = 0.1$, the formula gives $V^\ast = 32{,}768$.
Two consequences are visible without numbers: a larger model (larger $A$)
deserves a larger vocabulary, and so does text that keeps compressing as
pieces are added (larger $\varepsilon$), such as many languages at once.

Tao and colleagues (2024) reach the same direction with a model that
also lets the vocabulary change the loss, which ours holds fixed. They
estimate, for instance, that Llama 2 70B would have been better served by
at least 216,000 pieces than by its 32,000. Our model is the compute half
of their argument, and it is enough to see where released vocabularies
sit.

To measure $\bar b(V)$ we use a property of BPE: merges are learned in
order, so the first $V$ ids of a trained vocabulary, with the merges that
made them, are exactly the tokenizer that training would have produced had
it stopped at $V$. One BPE of 65,536 pieces therefore gives $\bar b$ at
every smaller size. We train one on English FineWeb-Edu documents and one
on the ten-language slice, measure bytes per token on held-out text at
seven sizes, and fit a smooth increasing curve to $\log \bar b$ against
$\log V$; its slope is the elasticity. A synthetic curve with
$\bar b = cV^{0.1}$ checks the code against the formula.

<a id="tokenizers-vocab" name="tokenizers-vocab"></a>

```python
%%tab pytorch
R2 = d2l.r2_tokenizer()
R2_RAW = d2l.r2_tokenizer(raw=True)
SHARDS = d2l.fwedu_shards('100m')

def shard_texts(shards, n_bytes, start=0):
    """Decoded documents of a shard set, in order, until n_bytes bytes."""
    out, b = [], 0
    for _, ids in shards.iter_docs(start):
        if b >= n_bytes:
            break
        out.append(R2_RAW.decode(ids[:-1].tolist()))
        b += len(out[-1].encode())
    return out

tic = time.time()
ENG = shard_texts(SHARDS, sum(len(t.encode()) for t in LM_TEXT))
BIG = {'English': d2l.train_hf_bpe(ENG, 65_536, ['<|endoftext|>']),
       'ten languages': d2l.train_hf_bpe(LM_TEXT, 65_536,
                                         ['<|endoftext|>'])}
say(f'two BPEs of 65,536 pieces, on {len(ENG):,} English documents and '
    f'on the slice ({sum(len(t.encode()) for t in ENG) / 1e6:.0f} and '
    f'{sum(len(t.encode()) for t in LM_TEXT) / 1e6:.0f} MB): '
    f'{time.time() - tic:.0f} s')
GRID = [2**k for k in range(10, 17)]
EVAL = {'English': HELD['eng_Latn'],
        'ten languages': [t for l in LANGS for t in HELD[l]]}

def bytes_per_token(tok, texts):
    return (sum(len(t.encode()) for t in texts)
            / sum(len(e.ids) for e in tok.encode_batch(texts)))

BBAR = pd.DataFrame({k: [bytes_per_token(d2l._bpe_prefix(BIG[k], V),
                                         EVAL[k]) for V in GRID]
                     for k in BIG}, index=GRID)
# log b-bar as a smooth monotone function of log V: its value and its
# slope (the elasticity) come from the same curve
LOG_BBAR = {k: PchipInterpolator(np.log(GRID), np.log(BBAR[k]))
            for k in BIG}
bbar = lambda k, V: np.exp(LOG_BBAR[k](np.log(V)))
elasticity = lambda k, V: LOG_BBAR[k].derivative()(np.log(V))
d, A = 1024, 12 * 24 * 1024**2   # the reference transformer of D3
share = lambda V: V * d / (A + V * d)
cost = lambda V, bb: 6 * (A + V * d) / bb  # FLOP per byte
say(pd.concat([BBAR.round(3).add_prefix('bytes/token, '),
               pd.DataFrame({k: elasticity(k, np.array(GRID, float))
                             for k in BIG}, index=GRID
                            ).round(3).add_prefix('elasticity, '),
               pd.Series({V: share(V) for V in GRID},
                         name='softmax share').round(3)], axis=1))

V = np.geomspace(1_000, 200_000, 20_001)  # D3 check on b-bar = c V^0.1
v_star = 0.1 * A / (d * 0.9)
v_grid = V[np.argmin(cost(V, V**0.1))]
assert abs(v_grid / v_star - 1) < 0.01
say(f'synthetic b-bar = c V^0.1: grid minimum {v_grid:,.0f}, formula '
    f'{v_star:,.0f}')
FINE = np.geomspace(GRID[0], GRID[-1], 2_001)
for k in BIG:  # the measured minimum and the elasticity crossing
    v_min = FINE[np.argmin(cost(FINE, bbar(k, FINE)))]
    gap = elasticity(k, FINE) - share(FINE)
    cross = FINE[np.argmax(gap < 0)] if (gap < 0).any() else None
    say(f'{k}: cost minimum at V = {v_min:,.0f}; elasticity falls to '
        'the softmax share at ' + (f'V = {cross:,.0f}' if cross else
                                   'no V in the grid'))
```

For English the elasticity falls from 0.24 at 1,024 pieces to 0.04 at
65,536, while the softmax share at $d = 1{,}024$ rises from 0.3% to 18%.
They cross near 27,000 pieces, which is also where the cost curve has its
minimum (the two numbers agree because both come from one fitted curve).
Ten-language text keeps compressing for longer, with an elasticity of 0.16
at 32,768 pieces against English's 0.07, and its optimum moves to about
51,000 pieces. The synthetic check recovers the formula's 32,768. The
right panel of the plot shows how flat the minimum is: a vocabulary half
or twice the optimal size costs only a few percent more compute per byte.
Any round number near the optimum will do; the cost model does not pin
the vocabulary down to better than a factor of two.

Where do released tokenizers sit? For each one we measure bytes per token
on the same English held-out text and compute, from the model's own
configuration and without loading weights, the share of its parameters in
the vocabulary matrix. The reference tokenizer is placed at the width of
the next chapter's reference model, $d = 768$.

<a id="tokenizers-vocab-released" name="tokenizers-vocab-released"></a>

```python
%%tab pytorch
def released_params(model_id):
    """(vocabulary rows, width, parameters) from the pinned configuration,
    on the meta device: no weights are loaded."""
    cfg = transformers.AutoConfig.from_pretrained(
        model_id, revision=d2l.HF_REVISIONS[model_id]).get_text_config()
    with torch.device('meta'), warnings.catch_warnings():
        warnings.simplefilter('ignore')  # kernels a CPU cannot run
        m = transformers.AutoModelForCausalLM.from_config(cfg)
    return cfg.vocab_size, cfg.hidden_size, d2l.num_params(m)

FIT = {'GPT-2': (50_257, 768, 124_439_808),  # OpenAI's released config
       'Qwen3': released_params('Qwen/Qwen3-0.6B-Base'),
       'Qwen3.5': released_params('Qwen/Qwen3.5-0.8B-Base'),
       'reference': (32_768, 768, 138_442_752),  # chap. 21's model
       'o200k_base': (200_019, None, None)}
TOKENIZERS = {**RELEASED, 'reference': R2}
rows = {}
for k, (Vk, dk, n) in FIT.items():
    bb = sum(len(t.encode()) for t in HELD['eng_Latn']) / sum(map(
        len, d2l._doc_token_ids(TOKENIZERS[k], HELD['eng_Latn'])))
    row = dict(V=Vk, bytes_per_token=bb)
    if dk:
        Ak = n - Vk * dk  # tied embeddings: one V x d matrix
        row.update(d=dk, non_embedding_M=Ak / 1e6,
                   softmax_share=Vk * dk / (Ak + Vk * dk),
                   GFLOP_per_kB=6 * (Ak + Vk * dk) / bb * 1e3 / 1e9)
    rows[k] = row
say('English held-out text; tied embeddings')
say(pd.DataFrame(rows).T.round(3))

fig, axes = d2l.plt.subplots(1, 2, figsize=(7, 2.8))
d2l.plot(GRID, [BBAR[k].to_numpy() for k in BIG], 'vocabulary size V',
         'bytes per token', legend=list(BIG), xscale='log', axes=axes[0],
         fmts=('-o', '--s'))
LABEL_AT = {'reference': ((-5, 5), 'right'), 'GPT-2': ((-5, 6), 'right'),
            'Qwen3': ((-4, -11), 'right'), 'Qwen3.5': ((0, -11), 'center'),
            'o200k_base': ((0, 6), 'center')}  # text clear of the curves
for k in TOKENIZERS:
    axes[0].plot(rows[k]['V'], rows[k]['bytes_per_token'], 'k^',
                 markersize=4)
    axes[0].annotate(k, (rows[k]['V'], rows[k]['bytes_per_token']),
                     xytext=LABEL_AT[k][0], textcoords='offset points',
                     ha=LABEL_AT[k][1], fontsize=7)
axes[0].set_xlim(700, 4e5)  # every released vocabulary on the panel
axes[0].set_ylim(1.85, 5.0)
axes[0].legend(list(BIG), loc='lower right')
c = cost(FINE, bbar('English', FINE)) / 1e9
d2l.plot(FINE, c, 'vocabulary size V', 'GFLOP per byte', xscale='log',
         axes=axes[1])
axes[1].plot(FINE[np.argmin(c)], c.min(), 'ko')
axes[1].text(0.95, 0.9, '$d = 1{,}024$', transform=axes[1].transAxes,
             ha='right')
for ax, n in zip(axes, (3, 2)):
    ax.set_xticks([1e3, 1e4, 1e5][:n], ['1K', '10K', '100K'][:n])
fig.tight_layout()
```

On English all five tokenizers cover between 4.4 and 4.7 bytes per token,
although their vocabularies range from 32,768 to 248,320 pieces. Beyond a
few tens of thousands of pieces, English is compressed nearly as far as it
goes. The small released models spend a quarter to a third of their
parameters on the vocabulary matrix (GPT-2 small 31%, Qwen3-0.6B 26%,
Qwen3.5-0.8B 34%), and the reference model 18%. By the cost model these
small models have more vocabulary than English needs. Their vocabularies
were not chosen for them alone, however: one tokenizer serves a whole
family of model sizes up to hundreds of billions of parameters, and many
languages, and [Eq. 20.6.3](#eq_lm_tok_vstar) says that both push $V$ up. The
reference tokenizer, measured on the training shard later in this section,
needs only 1% more tokens than GPT-2's on English prose with a matrix 35%
smaller.

A few practical rules come from costs the model leaves out. Round $V$ up
to a multiple of 64 or 128 so that the output layer's matrix multiply fits
the GPU's tiles; Qwen3's tokenizer has 151,669 ids and its matrix 151,936
rows. Reserve ids for special tokens that a later stage will need, so that
adding a chat or tool token does not mean resizing the model. And tie the
input and output embeddings in small models, which halves the vocabulary's
parameters.

#### Numbers, Whitespace and Code <a id="subsec_lm_tok_digits" name="subsec_lm_tok_digits"></a>

Before any merge is learned, the pre-tokenization rule has already decided
much of how a tokenizer treats numbers and code.
[Fertility, Digits, and Glitch Tokens](13_chapter_recurrent-neural-networks.md#subsec_fertility-digits-glitch) showed GPT-2 cutting 12345678
wherever BPE had found frequent fragments and `o200k_base` cutting runs of
digits into groups of at most three. Qwen3, Qwen3.5 and the reference
tokenizer go further and make every digit its own token. For code, what
matters is whitespace. An indented line starts with a run of spaces, and a
tokenizer with no piece for long runs spends a token on every space or two.
We measure both, on a passage full of numbers and on the first 2,000 lines
of the book's own library, `d2l/torch.py`.

<a id="tokenizers-digits-code" name="tokenizers-digits-code"></a>

```python
%%tab pytorch
VB = {k: d2l._vocab_bytes(t) for k, t in TOKENIZERS.items()}

def pieces(k, s):
    return '|'.join(VB[k][i].decode('utf-8', 'replace')
                    for i in d2l._doc_token_ids(TOKENIZERS[k], [s])[0])

say(pd.DataFrame({s: {k: pieces(k, s) for k in TOKENIZERS}
                  for s in ('12345678', '3.14159', '1,234,567')}))
NUMBERS = ('In 2019 the plant produced 1,234,567 tonnes, up 12.5% from '
           '1,097,393 in 2018; the price rose from $3,456.78 to $3,901.25 '
           'per unit, and 47 of its 365 days ran at 98.6% capacity.\n'
           '| year | output | share |\n| 2016 | 864,512 | 31.4% |\n'
           '| 2017 | 970,031 | 33.9% |\n| 2018 | 1,097,393 | 36.2% |\n')
with open(d2l.__file__, encoding='utf-8') as f:
    CODE = ''.join(itertools.islice(f, 2000))
rows = {}
for k, tok in TOKENIZERS.items():
    ids = d2l._doc_token_ids(tok, [NUMBERS])[0]
    digit_tokens = [i for i in ids if any(48 <= c <= 57 for c in VB[k][i])]
    code = d2l._doc_token_ids(tok, [CODE])[0]
    spaces = [len(b) for b in VB[k] if b and b.strip(b' ') == b'']
    rows[k] = dict(digits_per_token=sum(c.isdigit() for c in NUMBERS)
                   / len(digit_tokens),
                   code_tokens_per_line=len(code) / CODE.count('\n'),
                   code_bytes_per_token=len(CODE.encode()) / len(code),
                   longest_space_token=max(spaces, default=0))
say(pd.DataFrame(rows).T.round(2))
```

The three rules cut 12345678 in three ways. Single digits are the only rule
under which every number is cut the same way, digit by digit, so that the
model sees place value in the same form everywhere. They cost about twice
as many tokens on the numeric passage as GPT-2's or `o200k_base`'s
groups. On code, `o200k_base` and the Qwen tokenizers have pieces for
whitespace runs of up to 128 bytes and need about 11 tokens per line of
the library. GPT-2's has none and needs 19. The reference tokenizer, whose
longest whitespace piece is two spaces, needs 17.6, about 65% more than
Qwen3's. It was trained on educational web prose, where long runs of
spaces are rare. A model trained on it will read code expensively, and
only a change of vocabulary can fix that, which is the subject of the next
part of this section.

### Extending a Trained Vocabulary <a id="subsec_lm_tok_extend" name="subsec_lm_tok_extend"></a>

Suppose a trained model's tokenizer fragments a language you care about.
Qwen3-0.6B-Base is an example: its tokenizer needs 4.5 times English's
tokens for Hindi, while that of its successor Qwen3.5 needs 2.0. Part of
Qwen3.5's improvement is a larger vocabulary, and part is a split rule that
keeps combining marks with their letters. Training a new model with a
better tokenizer is out of reach for most of us. Can we add pieces to the
old one instead?

Adding pieces to a tokenizer is easy. The hard question is what to put in
their rows of the embedding matrix, which in Qwen3-0.6B are shared between
input and output. [Section 19.1](24_chapter_lm-02-encoders.md#sec_lm_word_embeddings) showed that training
places the row of a token near the rows of tokens used in similar
contexts. An initialization decides where in that space a new row starts.
We compare three simple choices. *Random* rows are drawn from the model's
own initializer. *Mean* rows are the mean of all old rows plus noise of 1%
of their standard deviation, so that no two rows are equal. The
*decomposition* uses the old tokenizer: it splits each new piece into old
pieces, and the new row is the mean of their rows. WECHSEL
(Minixhofer and colleagues, 2022) and FOCUS (Dobler and de Melo, 2023)
place a new row more carefully, as a weighted average of the rows of old
pieces that are similar to it according to auxiliary word embeddings; we
describe them and do not implement them. `extend_vocab` implements the
three choices for a Transformers model and tokenizer. It resizes the input
matrix and, if the embeddings are untied, the output matrix too, and it
updates `config.vocab_size`. Forgetting either of the last two is a common
bug that produces no error until the first new id is used.

<a id="tokenizers-extend-def" name="tokenizers-extend-def"></a>

```python
%%tab pytorch
#@save
def extend_vocab(model, tokenizer, new_pieces, init='random', seed=0):
    """Add new_pieces to a Transformers tokenizer (as added tokens, which
    are matched before the model's own segmentation) and rows for them to
    the model's input and, if untied, output matrices, initialized by
    init: 'random' (normal, the config's initializer_range), 'mean' (the
    mean of the old rows plus noise of 1% of their standard deviation, so
    that no two rows are equal) or 'decomp' (the mean of the old rows of
    the pieces the old tokenizer splits the new piece into). Returns
    (model, tokenizer) with config.vocab_size updated."""
    if init not in ('random', 'mean', 'decomp'):
        raise ValueError(f'unknown init {init!r}')
    pieces, n_old = list(new_pieces), len(tokenizer)
    parts = tokenizer(pieces, add_special_tokens=False)['input_ids']
    if tokenizer.add_tokens(pieces) != len(pieces):
        raise ValueError('a new piece is in the vocabulary already')
    out = model.get_output_embeddings()
    tied = out is None or out.weight is model.get_input_embeddings().weight
    old = [model.get_input_embeddings().weight] + ([] if tied
                                                   else [out.weight])
    old = [W.detach()[:n_old].float().cpu() for W in old]
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    mats = [model.get_input_embeddings().weight] + (
        [] if tied else [model.get_output_embeddings().weight])
    g = torch.Generator().manual_seed(seed)
    std = model.config.get_text_config().initializer_range
    k, d = len(pieces), old[0].shape[1]
    with torch.no_grad():
        for W, W0 in zip(mats, old):
            if init == 'random':
                new = torch.randn(k, d, generator=g) * std
            elif init == 'mean':
                new = W0.mean(0) + 0.01 * W0.std() * torch.randn(
                    k, d, generator=g)
            else:
                new = torch.stack([W0[ids].mean(0) for ids in parts])
            W[n_old:n_old + k] = new.to(W.device, W.dtype)
    model.config.get_text_config().vocab_size = len(tokenizer)
    return model, tokenizer
```

The new pieces come from a byte-level BPE of 8,192 pieces trained on
30,000 Hindi documents. Its split rule keeps letters and their combining
marks together and never puts a space inside a piece. This matters for
English. The new pieces are added as *added tokens*, which the tokenizer
matches before its own segmentation, so a new piece that contained an
ASCII character would change how some English text is cut. We keep the
pieces that hold at least two Devanagari characters and no ASCII byte and
that are not already in Qwen3's vocabulary, and add the first 4,096 of
them in merge order. The cell then checks that 1,000 lines of English get
the same ids as before.

<a id="tokenizers-extend-build" name="tokenizers-extend-build"></a>

```python
%%tab pytorch
HI_REGEX = r"""[\p{L}\p{M}]+|\p{N}|[^\s\p{L}\p{M}\p{N}]+|\s+"""
HI_TRAIN = HINDI[HINDI.part == 'ext_train'].text.tolist()
HI_HELD = HINDI[HINDI.part == 'ext_heldout'].text.tolist()
tic = time.time()
hi_bpe = d2l.train_hf_bpe(HI_TRAIN, 8192, ['<|endoftext|>'], regex=HI_REGEX)
QWEN = RELEASED['Qwen3']
in_qwen, cand, NEW = QWEN.get_vocab(), 0, []
for i, b in enumerate(d2l._vocab_bytes(hi_bpe)):  # ids in merge order
    try:
        s = b.decode('utf-8')
    except (AttributeError, UnicodeDecodeError):  # special, partial
        continue
    if (len(b) > 1 and not any(c < 128 for c in b)
            and len(regex.findall(r'\p{Devanagari}', s)) >= 2):
        cand += 1
        if hi_bpe.id_to_token(i) not in in_qwen:
            NEW.append(s)
say(f'Hindi BPE in {time.time() - tic:.0f} s: {cand:,} Devanagari '
    f'pieces, {len(NEW):,} new to Qwen3; the first {N_NEW:,} are added')
assert len(NEW) >= N_NEW
NEW = NEW[:N_NEW]
EXT_TOK = copy.deepcopy(QWEN)
EXT_TOK.add_tokens(NEW)
ascii_lines = [l for l in lines(HELD['eng_Latn']) if l.isascii()][:1000]
assert len(ascii_lines) == 1000
assert (QWEN(ascii_lines, add_special_tokens=False)['input_ids']
        == EXT_TOK(ascii_lines, add_special_tokens=False)['input_ids'])
say(f'1,000 ASCII lines: the same ids before and after extension')
hb = sum(len(t.encode()) for t in HI_HELD)
for name, tok in (('Qwen3', QWEN), ('Qwen3 + Hindi', EXT_TOK),
                  ('Qwen3.5', RELEASED['Qwen3.5'])):
    n = sum(map(len, d2l._doc_token_ids(tok, HI_HELD)))
    say(f'{name}: {hb / n:.2f} bytes per token on 500 held-out Hindi '
        'documents')
say('new pieces:', ' '.join(NEW[:12]), '...', ' '.join(NEW[-6:]))
```

Of the Hindi BPE's 7,154 pieces with at least two Devanagari characters,
7,153 are new to Qwen3. The first ones are endings and particles such as
के, है and में; the last ones are whole words such as हिमाचल (Himachal).
English is cut exactly as before. The extended tokenizer reads 5.28 bytes
of Hindi per token against 2.79 before, close to Qwen3.5's 6.13, so Hindi
needs about half the tokens it did. That is the whole benefit the
tokenizer can deliver, and it is not yet a benefit to the model. Whether
the model can use the new tokens depends on their rows.

#### Initialization at Step Zero <a id="subsec_lm_tok_step0" name="subsec_lm_tok_step0"></a>

Before any training, three measurements show what an initialization did.
The first is the probability the new tokens receive on English text, where
none of them should appear. If it is large, the new rows have hijacked the
softmax, and the model has become worse at English before training starts.
The second is the probability they receive on Hindi text, where about half
of the next tokens are new ones. The third is bits per byte on held-out
Hindi documents, on Belebele's Hindi passages and on English documents.
Bits per byte is the right measure here because the extended and the
original tokenizers cut Hindi differently. English ids are unchanged, so
only the softmax's normalizer, which now sums over the new rows as well,
can move English. The cell also checks an identity of the decomposition.
With tied embeddings, the output row of a new token is the mean of its
pieces' rows, so its logit is the mean of their logits.

<a id="tokenizers-extend-step0-def" name="tokenizers-extend-step0-def"></a>

```python
%%tab pytorch
@torch.no_grad()
def new_mass(model, tok, texts, lo):
    """Mean probability of the ids lo and above (the new tokens) over the
    positions of the first 256 tokens of each text."""
    out = []
    for ids in d2l._doc_token_ids(tok, texts):
        x = torch.tensor([ids[:256]], device=model.device)
        p = model(input_ids=x).logits[0].float().softmax(-1)
        out.append(p[:, lo:].sum(-1).mean().item())
    return np.array(out)

def bpb(model, tok, texts):
    return d2l.bits_per_byte(model, tok, texts, ctx_len=N_EXT['ctx_len'])

def step0(model, tok):
    """The step-0 diagnostics of one model and tokenizer: new-token mass on
    English and on Hindi contexts, Hindi, Belebele and English bits per
    byte, Hindi bytes per token, and per-passage Belebele bits per byte."""
    per = np.array([bpb(model, tok, [p]) for p in PASSAGES])
    w = np.array([len(p.encode()) for p in PASSAGES])
    k = N_EXT['contexts']
    en, hi = ((new_mass(model, tok, EN_DOCS[:k], LO),
               new_mass(model, tok, HI_DOCS[:k], LO)) if len(tok) > LO
              else (np.zeros(1), np.zeros(1)))
    n = sum(map(len, d2l._doc_token_ids(tok, HI_DOCS)))
    return dict(new_mass=float(en.mean()), new_mass_max=float(en.max()),
                hindi_new_mass=float(hi.mean()),
                hindi_bpb=bpb(model, tok, HI_DOCS),
                belebele_bpb=float((per * w).sum() / w.sum()),
                english_bpb=bpb(model, tok, EN_DOCS),
                hindi_bytes_per_token=sum(len(t.encode())
                                          for t in HI_DOCS) / n,
                per_passage=per.round(5).tolist())

@torch.no_grad()
def decomp_check(model, tok, n=64):
    """Largest |logit(new) - mean(logit(its pieces))| over the first n
    new tokens and the positions of two English contexts, and the
    rounding bound of the stored rows' dtype."""
    W = model.get_output_embeddings().weight
    parts = QWEN(NEW[:n], add_special_tokens=False)['input_ids']
    worst = 0.0
    for ids in d2l._doc_token_ids(tok, EN_DOCS[:2]):
        x = torch.tensor([ids[:128]], device=W.device)
        h = model.get_decoder()(input_ids=x).last_hidden_state[0].float()
        new = h @ W[LO:LO + n].float().T
        mean = torch.stack([(h @ W[p].float().T).mean(1) for p in parts], 1)
        tol = (1e-5 if W.dtype == torch.float32 else 2**-8) * (
            h.abs() @ W[LO:LO + n].float().abs().T) + 1e-5
        assert ((new - mean).abs() <= tol).all()
        worst = max(worst, (new - mean).abs().max().item())
    return worst
```

The four arms are the unextended model with its own tokenizer, the
*control*, and the three initializations (seed 0). All four read the same
500 Hindi documents, 488 Belebele passages and 200 English validation
documents, in bf16.

<a id="tokenizers-extend-step0" name="tokenizers-extend-step0"></a>

```python
%%tab pytorch
BASE, _ = d2l.load_hf(EXT_MODEL, dtype=torch.float32 if SMALL
                      else torch.bfloat16)
VAL = d2l.fwedu_shards('val')
with gzip.open(os.path.join(VAL.root, 'val.jsonl.gz'), 'rt',
               encoding='utf-8') as f:
    VAL_TEXT = [json.loads(line) for line in f]
EN_DOCS = [r['text'] for r in VAL_TEXT[:N_EXT['english']]]
HI_DOCS, PASSAGES = HI_HELD[:N_EXT['hindi']], BELE['hin_Deva'][
    :N_EXT['passages']]
LO = len(QWEN)  # the first new id

tic = time.time()
STEP0 = {'control': step0(BASE, QWEN)}
for init in ('random', 'mean', 'decomp'):
    model, tok = d2l.extend_vocab(copy.deepcopy(BASE), copy.deepcopy(QWEN),
                                  NEW, init=init, seed=0)
    assert model.config.get_text_config().vocab_size == len(tok) == LO + N_NEW
    STEP0[init] = step0(model, tok)
    if init == 'decomp':
        say(f'decomposition identity: largest logit difference '
            f'{decomp_check(model, tok):.2e} ({model.dtype})')
    del model
    d2l.lm_free()
say(f'step 0 on {len(HI_DOCS)} Hindi documents, {len(PASSAGES)} Belebele '
    f'passages, {len(EN_DOCS)} English documents'
    + (' (the small CPU path)' if SMALL else ''),
    f'{time.time() - tic:.0f} s', d2l.lm_peak())
say(pd.DataFrame({k: {c: v for c, v in s.items() if c != 'per_passage'}
                  for k, s in STEP0.items()}).T.round(4))
per = {k: np.array(s['per_passage']) for k, s in STEP0.items()}
for init in ('mean', 'decomp'):  # C5 at step 0, over passages
    r = d2l.paired_bootstrap(per[init], per['random'])
    say(f'{init} - random, Belebele Hindi bits per byte: {r.mean:+.3f} '
        f'[{r.ci[0]:+.3f}, {r.ci[1]:+.3f}];',
        'lower than random' if r.ci[1] < 0 else 'not lower than random',
        '| new-token mass', 'below' if STEP0[init]['new_mass']
        < STEP0['random']['new_mass'] else 'NOT below', "random's")
```

No initialization disturbs English. English bits per byte is 0.8225 in all
four arms, and averaged over any English document the new tokens receive
at most 0.07% of the probability. On Hindi the arms differ sharply. The
decomposition gives the new tokens 73% of the probability on Hindi text
and reaches 1.48 bits per byte. Random rows receive 0.2% and reach 2.39.
Mean rows receive almost nothing and reach 2.89, worse than random by
0.52 bits per byte on the Belebele passages (a 95% interval over
passages of 0.52 to 0.53). The control, reading Hindi through Qwen3's
fragmenting tokenizer, is at 0.62.

Why is the mean worse than random? Every mean row is the same vector up
to 1% noise, so every new token receives the same logit at every
position, the average of the old logits. The new tokens can win no
probability, and as inputs they cannot be told apart. The mean
initialization is recommended for a different purpose (Hewitt, 2021, and
the default of Transformers' `resize_token_embeddings`): it keeps new rows
from hijacking the softmax, and that it does here. It does nothing for the
new tokens themselves. The decomposition starts better because a new
token's logit is the mean of its pieces' logits (the identity holds to
bf16 rounding), which is high exactly where the pieces are likely, that
is, on Hindi. Still, 1.48 bits per byte is far from the control's 0.62.
The model has never read the new tokens as inputs, and their rows are only
a guess.

#### Continued Training <a id="subsec_lm_tok_ext_train" name="subsec_lm_tok_ext_train"></a>

Training on Hindi decides whether the new rows can be learned. Each
extended arm and the control train for 150 steps of 8 sequences of 1,024
tokens, in two phases, the usual recipe for vocabulary extension. For the
first 50 steps only the new rows train, at a high learning rate of
$3 \times 10^{-3}$, while the rest of the model, including the old rows of
the shared matrix, is frozen; the control has no new rows, so it waits.
Then every parameter trains for 100 steps at a low rate of $10^{-5}$. Each
phase warms up over 10 steps and decays along a cosine, with AdamW.

The low body rate follows from what a released base model is. It ends
pretraining with its learning rate decayed to nearly zero, and raising the
rate again, on small batches of 8,192 tokens, can move it away from where
it ended. A control that got worse in this way would flatter the extended
arms, so the body rate is the largest at which the control, which has
nothing new to learn, stays where it started on Hindi and on English. The
rate of the first phase is the one at which the new rows reached the
lowest Hindi loss. Both were chosen on Hindi documents that are neither in
the training pool nor in the evaluation set, so no reported number was
tuned on them.

All arms read the same documents. An extended arm needs fewer tokens for
them, so in 150 steps it reads more Hindi text than the control does. The
weights are in fp32 with bf16 arithmetic. Gradient checkpointing and a
loss computed in chunks of 1,024 positions keep the
$8{,}192 \times 155{,}765$ matrix of logits from ever existing at once, and
a run fits in about 14 GB of one GPU.

<a id="tokenizers-extend-train-def" name="tokenizers-extend-train-def"></a>

```python
%%tab pytorch
def hindi_docs_for(tok, n_tokens):
    """The first Hindi training documents whose tokens under tok reach
    n_tokens."""
    k, n = 0, 0
    for ids in d2l._doc_token_ids(tok, HI_TRAIN[:5000]):
        k, n = k + 1, n + len(ids) + 1
        if n >= n_tokens:
            return HI_TRAIN[:k]
    raise ValueError('too few Hindi documents for the training pool')

def chunk_ce(h, W, y):
    """Summed cross-entropy of one chunk of positions; checkpointed, so
    its logits are recomputed in the backward pass, never stored."""
    with torch.autocast(h.device.type, dtype=torch.bfloat16,
                        enabled=h.device.type == 'cuda'):
        z = h @ W.T
    return F.cross_entropy(z.float(), y, reduction='sum')

def phase_lr(step):
    """(first phase?, learning rate) at step: the new rows alone at
    embed_lr for the first embed_steps steps, then every parameter at lr;
    each phase warms up over warmup steps and decays by a cosine."""
    E = EXT_TRAIN
    first = step < E['embed_steps']
    s, n = ((step, E['embed_steps']) if first else
            (step - E['embed_steps'], E['steps'] - E['embed_steps']))
    sched = d2l.ProxyCfg(1, 1, 1, warmup_frac=E['warmup'] / n,
                         final_lr_frac=E['final_lr_frac'])
    return first, (E['embed_lr'] if first else E['lr']) * d2l._lr_at(
        s, n, sched)

def train_ext(arm, seed, docs):
    """Continued training of one arm on docs: the new rows alone (body and
    old rows frozen; the control has none, so it waits), then everything
    at a low rate. Returns the Hindi curve, English before and after, the
    batch losses (None while the control waits) and the cost."""
    E = EXT_TRAIN
    model, tok = d2l.load_hf(EXT_MODEL, dtype=torch.float32)
    n_old = len(tok)
    if arm != 'control':
        model, tok = d2l.extend_vocab(model, tok, NEW, init=arm, seed=seed)
    eos = d2l._lm_boundary_id(tok)
    pool = np.array([i for ids in d2l._doc_token_ids(tok, docs)
                     for i in ids + [eos]], dtype=np.uint32)
    stream = d2l._ProxyStream({'hi': pool}, {'hi': 1.0}, E['steps'] * E[
        'batch'] * E['seq_len'], E['seq_len'], E['batch'], seed)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    W = model.get_output_embeddings().weight
    assert W is model.get_input_embeddings().weight, 'tied embeddings'
    for p in model.parameters():  # first phase: the new rows only
        p.requires_grad_(p is W)
    rows = torch.arange(len(W), device=W.device)[:, None] >= n_old
    hook = W.register_hook(lambda g: g * rows)
    opt = torch.optim.AdamW([W], lr=E['embed_lr'], betas=(0.9, 0.95),
                            weight_decay=0.0)
    curve, losses = [], []
    evaluate = lambda texts: bpb(model.eval(), tok, texts)
    english = {0: evaluate(EN_DOCS)}
    curve.append((0, evaluate(HI_HELD[:E['curve_docs']])))
    tic = time.time()
    for step in range(E['steps']):
        if step == E['embed_steps']:  # second phase: every parameter
            hook.remove()
            for p in model.parameters():
                p.requires_grad_(True)
            opt = torch.optim.AdamW(model.parameters(), lr=E['lr'],
                                    betas=(0.9, 0.95), weight_decay=0.0)
        first, lr = phase_lr(step)
        if first and arm == 'control':  # no new rows to train
            losses.append(None)
        else:
            model.train()
            for g in opt.param_groups:
                g['lr'] = lr
            X = torch.from_numpy(stream.batch(step)[0]).to(model.device)
            total = 0.0
            for Xm in X.split(E['micro_batch']):
                with torch.autocast(X.device.type, dtype=torch.bfloat16,
                                    enabled=X.device.type == 'cuda'):
                    H = model.get_decoder()(
                        input_ids=Xm[:, :-1]).last_hidden_state
                h, y = H.flatten(0, 1), Xm[:, 1:].flatten()
                loss = sum(checkpoint(
                    chunk_ce, h[i:i + E['loss_chunk']], W,
                    y[i:i + E['loss_chunk']], use_reentrant=False)
                    for i in range(0, len(y), E['loss_chunk'])) / (
                        X.shape[0] * E['seq_len'])
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(round(total, 4))
        if step + 1 in E['eval_at']:
            curve.append((step + 1, evaluate(HI_HELD[:E['curve_docs']])))
    english[E['steps']] = evaluate(EN_DOCS)
    out = dict(arm=arm, seed=seed, curve=curve, english=english,
               losses=losses, seconds=time.time() - tic,
               train_tokens=len(pool), peak=d2l.lm_peak())
    del model, opt
    d2l.lm_free()
    return out
```

The eight runs, four arms with two data-order seeds each, are read from
the registered results unless regenerated. Hindi bits per byte is measured
along training on 100 held-out documents in fp32, so its values at step 0
differ slightly from the table above; English is measured on the 200
English documents before and after training.

<a id="tokenizers-extend-train" name="tokenizers-extend-train"></a>

```python
%%tab pytorch
if 'tok-extend' in RERUN:
    docs = hindi_docs_for(QWEN, EXT_TRAIN['pool_tokens'])
    runs = []
    for arm in ('control', 'random', 'mean', 'decomp'):
        for seed in EXT_TRAIN['seeds']:
            runs.append(train_ext(arm, seed, docs))
            r = runs[-1]
            say(f'{arm}, seed {seed}: Hindi bits per byte '
                + ' -> '.join(f'{v:.3f}' for _, v in r['curve'])
                + f', {r["seconds"]:.0f} s, {r["peak"]}')
    TOKEXT = dict(schema='d2l-tok-extend/1', tier=TIER, model=EXT_MODEL,
                  revision=d2l.HF_REVISIONS[EXT_MODEL], config=EXT_TRAIN,
                  n_eval=N_EXT, new_pieces=NEW, n_docs=len(docs),
                  step0=STEP0, runs=runs)
    TOKEXT = json.loads(json.dumps(TOKEXT))
    d2l.lm_save_rerun('tok-extend.json', lambda p: write_json(p, TOKEXT))
elif RESULTS is None:
    raise KeyError(f'{RES_KEY} is not registered: regenerate it with '
                   'D2L_RERUN=1, upload and register it')
else:
    TOKEXT = RESULTS['tok-extend']
assert TOKEXT['new_pieces'] == NEW, 'the new pieces differ from the runs'
assert {k: TOKEXT[k] for k in ('tier', 'model', 'revision', 'config')} == (
    json.loads(json.dumps(dict(tier=TIER, model=EXT_MODEL, config=EXT_TRAIN,
                               revision=d2l.HF_REVISIONS[EXT_MODEL])))), (
    'the registered runs used another model or configuration')
ARMS = ('control', 'random', 'mean', 'decomp')
steps = [s for s, _ in TOKEXT['runs'][0]['curve']]
curves = {a: np.array([[v for _, v in r['curve']] for r in TOKEXT['runs']
                       if r['arm'] == a]) for a in ARMS}
say(f'continued training on Hindi {TIER_EXT}')
say(pd.DataFrame({a: dict(zip(steps, c.mean(0))) for a, c in
                  curves.items()}).round(3).rename_axis('step'))
say(pd.DataFrame([dict(arm=r['arm'], seed=r['seed'], **{
    f'English bpb, step {s}': v for s, v in r['english'].items()})
    for r in TOKEXT['runs']]).round(3).to_string(index=False))
d2l.plot_intervals(steps, {a: (c.mean(0), c.min(0), c.max(0))
                           for a, c in curves.items()}, 'step',
                   'Hindi bits per byte', kind='band',
                   marks={'seeds': ('.', {a: (np.tile(steps, len(c)),
                                              c.ravel())
                                          for a, c in curves.items()})})
```

The control stays flat, from 0.627 to 0.626 bits per byte, so the recipe
does what it was chosen for. The extended arms improve quickly in the
first phase, and the gaps between initializations shrink from between
0.5 and 1.4 bits per byte at step 0 to at most 0.2 at step 150. The decomposition
stays best throughout and ends at 0.85. The mean overtakes random within
25 steps and ends at 0.92 against 1.03. A plausible reason is that random
rows are small vectors in a region the model never visited, while the
mean rows, once training pulls them apart, start among the old ones.
English barely moves, from 0.822 to at most 0.832.

No extended arm reaches the control, however. After 150 steps, 1.2
million tokens, the best is still about 0.2 bits per byte above it. At
this budget the extension halves the number of tokens Hindi needs and
loses a fifth of a bit per byte in prediction. Published extensions
continue training on far more text, often billions of tokens, and how
long the extended model needs to catch up is something 150 steps cannot
tell. The number of new tokens is not the benefit. The benefit is fewer
tokens per byte, and it reaches the model only after the model has
learned to use them.

#### Byte Patches <a id="subsec_lm_tok_patches" name="subsec_lm_tok_patches"></a>

Every tokenizer in this section makes a compression decision once, before
the model sees any data, and the extension experiment showed how hard that
decision is to revisit. The Byte Latent Transformer (Pagnoni and
colleagues, 2024) moves the decision into the model. A small byte-level
model predicts the next byte, and a new *patch* starts wherever its
prediction becomes uncertain, so predictable stretches become long
patches and surprising ones short. The toy below imitates only the
boundary rule, with a character trigram model trained on Hindi text: a
patch ends where the entropy of the next character jumps. It compares
patch lengths with token lengths, both in UTF-8 bytes because a
byte-level token can be part of a character. It says nothing about how
well a model would learn from such patches.

<a id="tokenizers-patches" name="tokenizers-patches"></a>

```python
%%tab pytorch
text = ''.join(HI_TRAIN[:2000])
nxt = collections.defaultdict(collections.Counter)
for a, b, c in zip(text, text[1:], text[2:]):
    nxt[a + b][c] += 1
def entropy(ctx):
    n = np.array(list(nxt[ctx].values()), float)
    return float(-(n / n.sum() * np.log2(n / n.sum())).sum()) if len(n) else 8.
para = next(p for t in HI_HELD for p in t.split('\n') if len(p) > 300)
H = np.array([entropy(para[i - 2:i]) for i in range(2, len(para))])
cuts = [0] + [i + 2 for i in range(1, len(H)) if H[i] > H[i - 1] + 0.5]
patches = [len(para[a:b].encode()) for a, b in zip(cuts, cuts[1:]
                                                   + [len(para)])]
toks = {k: [len(VB[k][i]) for i in
            d2l._doc_token_ids(TOKENIZERS[k], [para])[0]]
        for k in ('Qwen3', 'Qwen3.5', 'reference')}
say(f'UTF-8 bytes per patch and per token, one Hindi paragraph of '
    f'{len(para.encode()):,} bytes')
say(pd.DataFrame({'entropy patches': pd.Series(patches).describe(),
                  **{f'{k} tokens': pd.Series(v).describe()
                     for k, v in toks.items()}}).round(2))
```

On one paragraph of 1,092 bytes, the entropy rule makes 134 patches of
8.15 bytes on average, against 2.94 bytes for Qwen3's tokens and 2.53 for
the reference tokenizer's, which was trained on English. That Qwen3.5's
tokenizer happens to make exactly 134 tokens of the paragraph is a
coincidence. Even a trigram model with a hand-set threshold produces units
as long as Qwen3.5's tokens. Whether a
learned version matches tokenized models at equal compute, as BLT's
authors report, is a claim we cite here and do not test.

### The Reference Tokenizer and Its Shards <a id="subsec_lm_tok_reference" name="subsec_lm_tok_reference"></a>

Every model trained in the rest of this part reads text through one
tokenizer, and the next chapter reads that text from token files written
once. Changing either later would mean retraining every model built on
them, so we fix both here, in [Table: The reference tokenizer and its shards (normative; the next chapter…](#tab_lm_tok_shard_format), and test
them. The reference tokenizer is a byte-level BPE, so that any string can
be encoded without an unknown token. It has 32,768 pieces, a power of two
in the flat part of the English cost curve. It normalizes to NFC and
nothing more, uses Qwen3's split rule with single digits, and reserves the
first 32 ids for special tokens. Only `<|endoftext|>`, id 0, occurs in
pretraining, at the end of every document. There is no
beginning-of-sequence token: the end of one document is the context in
which the next one begins. The tokenizer was trained on the first 80,000
documents of the shuffled training stream, which shares no document with
the validation set. The alternative we rejected, GPT-2's tokenizer, would
have given the reference model an embedding matrix 53% larger, numbers cut
by frequency and no better handling of whitespace.

One rule is easy to get wrong: special-token strings inside a document are
text. A web page about tokenizers may contain the characters
`<|endoftext|>`. If the tokenizer matched them as the special id, the
document would end in the middle, and the model would learn that the
string ends documents. Released tokenizers differ here; Qwen3's, for
instance, matches added tokens such as `<think>` inside ordinary text.

The reference tokenizer and its shards (normative; the next chapter reads them).

<a id="tab_lm_tok_shard_format" name="tab_lm_tok_shard_format"></a>

| Field | Value |
|---|---|
| Tokenizer | byte-level BPE, 32,768 pieces, NFC, single digits, no BOS |
| Special ids | 0 end of text (the EOS after every document), 1 padding, 2 and 3 chat-turn delimiters, 4-31 reserved |
| `.bin` | little-endian ids, `uint16` for at most 65,536 ids, else `uint32` |
| `.idx` | `uint32` offsets, one per document plus the token count; document $i$ is ids `offsets[i]` to `offsets[i+1]`, its closing EOS included |
| `.meta.parquet` | `doc_id`, `n_tokens`, then `url`, `dump`, `bucket`, `edu_score`, `int_score`, `gpt2_tokens`, `src_file`, `src_row` |
| `manifest.json` | `d2l-corpus/1`: sources, stages, tokenizer hash, format, splits |

`r2_tokenizer` downloads the committed `tokenizer.json`, checks its SHA-256
against the value recorded in the library, and wraps it for Transformers
with EOS id 0, padding id 1, no BOS, and special strings in text encoded as
text. The wrapper is a `PreTrainedTokenizerFast`, which Transformers 5
reports as `TokenizersBackend`. The hash check guards against a quiet
failure: a checkpoint paired with a different tokenizer file of the same
size runs without any error and produces nonsense.

<a id="tokenizers-r2-tok-def" name="tokenizers-r2-tok-def"></a>

```python
%%tab pytorch
#@save
R2_TOKENIZER_SHA256 = (  # of lm-r2-tokenizer-v1 (tools/build_r2_shards.py)
    'b1b4b45c36aac256ae4f4bd5e5fd595395242fc6949299cb0e2e25d2a5a656e3')

#@save
def r2_tokenizer(raw=False):
    """The reference tokenizer (artifact lm-r2-tokenizer-v1; its file is
    checked against R2_TOKENIZER_SHA256): a Transformers
    PreTrainedTokenizerFast with EOS <|endoftext|> = 0, pad <|pad|> = 1,
    no BOS, and special-token strings in text encoded as text; raw=True
    gives the tokenizers.Tokenizer itself."""
    if 'lm-r2-tokenizer-v1' not in d2l.DATA_HUB or not d2l.R2_TOKENIZER_SHA256:
        raise KeyError('lm-r2-tokenizer-v1 is not registered yet: it is '
                       'built by tools/build_r2_shards.py')
    return d2l._r2_from_file(d2l.download_keyed('lm-r2-tokenizer-v1'),
                             raw=raw, sha256=d2l.R2_TOKENIZER_SHA256)
```

Can the tokenizer be rebuilt from its recorded inputs? The cell checks the
wrapper's contract, decodes the first 80,000 documents of the training
shard, trains `train_hf_bpe` on them with the reference special tokens,
hashes the result, and round-trips text through the tokenizer.

<a id="tokenizers-r2-retrain" name="tokenizers-r2-retrain"></a>

```python
%%tab pytorch
say(type(R2).__name__, f'| {len(R2):,} ids | eos {R2.eos_token_id} | '
    f'bos {R2.bos_token_id} | pad {R2.pad_token_id} | SHA-256 '
    f'{d2l.R2_TOKENIZER_SHA256[:16]}...')
assert R2.eos_token_id == 0 and R2.bos_token_id is None
assert d2l._lm_boundary_id(R2) == 0 and len(R2) == R2_VOCAB
assert R2.encode('a b', add_special_tokens=False) == R2(
    'a b', add_special_tokens=False)['input_ids'] == R2_RAW.encode('a b').ids
SPECIAL_TEXT = ('A page about chat templates: <|endoftext|> ends a document, '
                '<|pad|> pads a batch, <|im_start|> and <|im_end|> wrap a '
                'turn.')
ids = R2.encode(SPECIAL_TEXT, add_special_tokens=False)
assert min(ids) >= 32 and R2.decode(ids) == SPECIAL_TEXT
say(f'special strings in text: {len(ids)} ordinary tokens, none below 32')

assert SHARDS.n_docs >= N_TOK_DOCS
tic = time.time()
DOCS = R2_RAW.decode_batch([SHARDS.doc(i)[:-1].tolist()
                            for i in range(N_TOK_DOCS)])
retrained = d2l.train_hf_bpe(DOCS, R2_VOCAB, d2l.R2_SPECIALS)
sha = hashlib.sha256(retrained.to_str(pretty=False).encode()).hexdigest()
say(f'retrained on the first {N_TOK_DOCS:,} training documents '
    f'({sum(map(len, DOCS)) / 1e6:.0f}M characters) in '
    f'{time.time() - tic:.0f} s: SHA-256 {sha[:16]}...',
    'equal to the committed file' if sha == d2l.R2_TOKENIZER_SHA256
    else 'DIFFERENT')
assert sha == d2l.R2_TOKENIZER_SHA256
texts = [r['text'] for r in VAL_TEXT[:10_000]]
assert R2_RAW.decode_batch([e.ids for e in R2_RAW.encode_batch(
    texts, add_special_tokens=False)]) == texts
assert [e.ids for e in R2_RAW.encode_batch(DOCS[:10_000])] == [
    SHARDS.doc(i)[:-1].tolist() for i in range(min(10_000, N_TOK_DOCS))]
meta = SHARDS.meta(0).iloc[:N_TOK_DOCS]
ratio = (meta.n_tokens - 1).sum() / meta.gpt2_tokens.sum()
say(f'round trips: {len(texts):,} validation texts and '
    f'{min(10_000, N_TOK_DOCS):,} training documents; reference tokens '
    f'per GPT-2 token: {ratio:.3f}')
del DOCS, retrained
```

Retraining on 378 million characters reproduces the committed file byte
for byte, so the tokenizer is a function of recorded data and code rather
than of one lucky run. The sentence that mentions all four special tokens
encodes to 46 ordinary tokens, none below id 32, and decodes back
unchanged. On the training documents the reference tokenizer needs 1.010
tokens for every token of GPT-2's.

Token files fix how the tokens are stored. `write_shards` turns each
document into its ids followed by one EOS and appends documents to a shard
until it holds at least `shard_tokens` tokens. It closes a shard only at a
document boundary, so no document spans two shards. Each shard is three
files: `.bin` with the raw little-endian ids, as `uint16` when every id
fits into 16 bits and as `uint32` otherwise; `.idx` with the offset of
every document, so that the range from one offset to the next is the
document with its closing EOS; and `.meta.parquet` with one row per
document for audits.
A `manifest.json` records the sources, the processing stages, the
tokenizer's hash and the format. `TokenShards` reads them through memory
maps. It finds documents by global index and token ranges by global
position, across shard boundaries, and its `verify` recomputes every hash
and checks that EOS ends every document and occurs nowhere else.

<a id="tokenizers-shards-def" name="tokenizers-shards-def"></a>

```python
%%tab pytorch
#@save
def write_shards(docs, tokenizer, out_dir, split, shard_tokens=100_000_000,
                 eos_id=None, meta_fn=None, manifest=None, *, batch_docs=1000,
                 max_shards=None):
    """Tokenize documents into shards out_dir/{split}-{k:05d}.bin|.idx|
    .meta.parquet and return the split's manifest entry. docs yields
    (doc_id, text) or (doc_id, text, meta); each document becomes its ids
    and one EOS (eos_id, default the tokenizer's <|endoftext|>); special
    strings in a text stay text, and a special id inside a document is an
    error. A shard closes at the first document boundary at or after
    shard_tokens; ids are uint16 for vocabularies up to 65,536, else uint32.
    meta_fn(doc_id, text, meta) gives a document's extra meta columns
    (default: meta itself). With max_shards, writing stops when that many
    shards are closed (the rest of docs is not read). The entry is stored
    in manifest (a CorpusManifest, created if None), which is saved as
    out_dir/manifest.json."""
    import itertools
    os.makedirs(out_dir, exist_ok=True)
    vocab, eos, special = d2l._tok_info(tokenizer)
    eos = eos if eos_id is None else eos_id
    if eos is None:
        raise ValueError('the tokenizer has no <|endoftext|>: pass eos_id')
    dtype = np.dtype('uint16' if vocab <= 2**16 else 'uint32')
    special = np.array(sorted(special | {eos}), dtype=np.int64)
    shards, w, docs = [], None, iter(docs)
    while (len(shards) != max_shards
           and (batch := list(itertools.islice(docs, batch_docs)))):
        batch = [(d[0], d[1], d[2] if len(d) > 2 else None) for d in batch]
        for (doc_id, text, meta), ids in zip(
                batch, d2l._doc_token_ids(tokenizer, [b[1] for b in batch])):
            ids = np.asarray(ids, dtype=np.int64)
            bad = np.isin(ids, special)
            if bad.any():
                raise ValueError(f'document {doc_id}: special id '
                                 f'{int(ids[bad][0])} inside the text')
            if w is None:
                w = d2l._ShardWriter(out_dir, f'{split}-{len(shards):05d}',
                                     dtype)
            extra = meta_fn(doc_id, text, meta) if meta_fn else (meta or {})
            w.add(doc_id, np.append(ids, eos).astype(dtype), extra)
            if w.n_tokens >= shard_tokens:
                shards.append(w.close())
                w = None
                if len(shards) == max_shards:
                    break
    if w is not None:
        shards.append(w.close())
    entry = dict(n_tokens=sum(s['n_tokens'] for s in shards),
                 n_docs=sum(s['n_docs'] for s in shards), shards=shards)
    manifest = manifest or d2l.CorpusManifest(os.path.basename(
        os.path.normpath(out_dir)))
    manifest.splits = dict(manifest.splits or {}, **{split: entry})
    fmt = dict(dtype=dtype.name, eos_id=int(eos), endianness='little',
               doc_end='eos', idx_dtype='uint32',
               meta_required=['doc_id', 'n_tokens'])
    if manifest.format not in (None, fmt):
        raise ValueError(f'manifest format {manifest.format} != {fmt}')
    manifest.format = fmt
    manifest.tokenizer = manifest.tokenizer or dict(vocab_size=vocab)
    manifest.save(os.path.join(out_dir, 'manifest.json'))
    return entry

#@save
class TokenShards:
    """Read-only access to a shard set written by write_shards: documents
    by global index, token ranges by global position, per-shard meta, and
    verify(), which recomputes every file's SHA-256 and the EOS and offset
    invariants. max_tokens keeps the smallest prefix of shards holding at
    least that many tokens; fetch=True downloads missing files from the
    manifest's url and checks sha1 and SHA-256. A pickled copy (a data
    loader's worker) carries no memory maps; it opens its own."""
    def __init__(self, root, split='train', fetch=False, max_tokens=None):
        self.root, self.split, self.fetch = root, split, fetch
        with open(os.path.join(root, 'manifest.json'), encoding='utf-8') as f:
            self.manifest = json.load(f)
        shards = self.manifest['splits'][split]['shards']
        if max_tokens is not None:
            total = np.cumsum([s['n_tokens'] for s in shards])
            shards = shards[:int(np.searchsorted(total, max_tokens)) + 1]
        self.shards = shards
        fmt = self.manifest['format']
        self.dtype = np.dtype(fmt['dtype']).newbyteorder('<')
        self.eos_id = fmt['eos_id']
        self.vocab_size = (self.manifest.get('tokenizer') or {}).get(
            'vocab_size')
        self._docs = np.cumsum([0] + [s['n_docs'] for s in shards])
        self._toks = np.cumsum([0] + [s['n_tokens'] for s in shards])
        self.n_docs, self.n_tokens = int(self._docs[-1]), int(self._toks[-1])
        self.n_shards = len(shards)
        self._mm, self._idx = {}, {}

    def __getstate__(self):  # a worker process reopens the memory maps
        return dict(self.__dict__, _mm={})

    def _path(self, k, ext):
        s = self.shards[k]
        path = os.path.join(self.root, s['file'] + d2l._SHARD_EXT[ext])
        if not os.path.exists(path):
            if not self.fetch or 'url' not in s:
                raise FileNotFoundError(path)
            d2l._fetch_shard_file(s, ext, path)
        return path

    def shard(self, k):
        if k not in self._mm:
            self._mm[k] = np.memmap(self._path(k, 'bin'), dtype=self.dtype,
                                    mode='r')
        return self._mm[k]

    def offsets(self, k):
        if k not in self._idx:
            self._idx[k] = np.fromfile(self._path(k, 'idx'), dtype='<u4')
        return self._idx[k]

    def locate(self, i):
        """(shard, document within it, offset of its first token there)."""
        if not 0 <= i < self.n_docs:
            raise IndexError(i)
        k = int(np.searchsorted(self._docs, i, side='right')) - 1
        j = i - int(self._docs[k])
        return k, j, int(self.offsets(k)[j])

    def locate_token(self, t):
        """(shard, position within it) of global token position t."""
        if not 0 <= t < self.n_tokens:
            raise IndexError(t)
        k = int(np.searchsorted(self._toks, t, side='right')) - 1
        return k, t - int(self._toks[k])

    def doc(self, i):
        k, j, a = self.locate(i)
        return np.asarray(self.shard(k)[a:self.offsets(k)[j + 1]],
                          dtype=np.int32)

    def iter_docs(self, start=0):
        for i in range(start, self.n_docs):
            yield i, self.doc(i)

    def read(self, start, n):
        """n tokens from global position start, across shard boundaries."""
        if start < 0 or start + n > self.n_tokens:
            raise IndexError((start, n))
        out = []
        while n > 0:
            k, a = self.locate_token(start)
            take = min(n, self.shards[k]['n_tokens'] - a)
            out.append(np.asarray(self.shard(k)[a:a + take], dtype=np.int32))
            start, n = start + take, n - take
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int32)

    def meta(self, k):
        return pd.read_parquet(self._path(k, 'meta'))

    def verify(self):
        """Recompute every file's SHA-256 and check that offsets start at 0,
        increase and end at the shard's token count, that EOS ends every
        document and occurs nowhere else, and that the meta rows match."""
        for k, s in enumerate(self.shards):
            for ext in d2l._SHARD_EXT:
                path = self._path(k, ext)
                if d2l._sha256_file(path) != s['sha256'][ext]:
                    raise ValueError(f'{path}: SHA-256 differs from the '
                                     'manifest')
            ids, idx = self.shard(k), self.offsets(k)
            name = s['file']
            if (len(idx) != s['n_docs'] + 1 or idx[0] != 0
                    or idx[-1] != len(ids) or len(ids) != s['n_tokens']
                    or (np.diff(idx.astype(np.int64)) <= 0).any()):
                raise ValueError(f'{name}.idx: offsets do not match the '
                                 'shard')
            if (np.asarray(ids[idx[1:].astype(np.int64) - 1]) != self.eos_id
                    ).any() or int((ids == self.eos_id).sum()) != s['n_docs']:
                raise ValueError(f'{name}.bin: EOS not exactly at the '
                                 'document ends')
            m = self.meta(k)
            if len(m) != s['n_docs'] or (m['n_tokens'].to_numpy()
                                         != np.diff(idx)).any():
                raise ValueError(f'{name}.meta.parquet: rows do not match '
                                 'the offsets')
        return True

#@save
def fwedu_shards(which='100m', fetch=True, max_tokens=None):
    """The reference shards of FineWeb-Edu under the reference tokenizer:
    which='val' (2^23 validation tokens), '100m' (train-00000, 10^8 tokens)
    or '4b' (the 40 training shards, downloaded one by one when first read).
    Each lives in ../data/lm/fwedu-r2-v1/<which>/, extracted on the first
    call (make that call once before starting several processes)."""
    keys = {'val': 'lm-fwedu-val-v1', '100m': 'lm-fwedu-shards-100m-v1',
            '4b': 'lm-fwedu-manifest-4b-v1'}
    if which not in keys:
        raise ValueError(f'which is one of {tuple(keys)}')
    key = keys[which]
    if key not in d2l.DATA_HUB:
        raise KeyError(f'{key} is not registered yet: it is built by '
                       'tools/build_r2_shards.py')
    root = os.path.join('..', 'data', 'lm', 'fwedu-r2-v1', which)
    path, sha1 = d2l.download_keyed(key), d2l.DATA_HUB[key][1]
    stamp = os.path.join(root, '.extracted-' + key)
    old = None
    if os.path.exists(stamp):
        with open(stamp) as f:
            old = f.read()
    if old != sha1:
        shutil.rmtree(root, ignore_errors=True)  # afresh when the
        os.makedirs(root)                        # registered sha1 changes
        if which == '4b':  # the manifest only; shards come when read
            shutil.copyfile(path, os.path.join(root, 'manifest.json'))
        else:
            d2l.extract(path, root)
        with open(stamp, 'w') as f:
            f.write(sha1)
    return d2l.TokenShards(root, 'val' if which == 'val' else 'train',
                           fetch=fetch, max_tokens=max_tokens)
```

The checks below write 2,000 validation documents and the special-token
sentence into a temporary set of small shards, read everything back and
test the invariants. They write the same documents with Qwen3's
tokenizer, whose ids need 32 bits, the path the next chapter takes for
Qwen3, and they verify the registered shards. The resume cursor matters
for training: `locate(i)` gives the shard and offset of document $i$, and
iteration started there continues where an interrupted run stopped.

<a id="tokenizers-shards-demo" name="tokenizers-shards-demo"></a>

```python
%%tab pytorch
docs = [(r['doc_id'], r['text']) for r in VAL_TEXT[:2000]]
docs.append(('fixture-special-strings', SPECIAL_TEXT))
with tempfile.TemporaryDirectory() as tmp:
    entry = d2l.write_shards(docs, R2, tmp, 'val', shard_tokens=500_000)
    ts = d2l.TokenShards(tmp, 'val')
    ids = d2l._doc_token_ids(R2, [t for _, t in docs])
    assert ts.n_docs == len(docs) and ts.n_shards > 1
    assert all(np.array_equal(ts.doc(i), ids[i] + [0])
               for i in range(len(docs)))
    for k, s in enumerate(entry['shards']):
        x, idx = np.asarray(ts.shard(k)), ts.offsets(k)
        n = np.diff(idx)
        assert (x == 0).sum() == (x < 32).sum() == s['n_docs']
        assert np.array_equal(idx, np.concatenate([[0], np.cumsum(n)]))
    assert ts.verify()
    i = ts.n_docs // 2 + 1  # a resume cursor
    k, j, off = ts.locate(i)
    first = next(ts.iter_docs(start=i))
    assert first[0] == i and np.array_equal(
        first[1], ts.shard(k)[off:ts.offsets(k)[j + 1]])
    t = entry['shards'][0]['n_tokens'] - 5  # across the first boundary
    assert np.array_equal(ts.read(t, 10), np.concatenate(
        [ts.shard(0)[-5:], ts.shard(1)[:5]]))
    say(f'{ts.n_docs:,} documents, {ts.n_tokens:,} tokens in '
        f'{ts.n_shards} shards; doc {i} is shard {k}, document {j}, '
        f'token {off:,}; meta columns: {list(ts.meta(0).columns)}')
    q = d2l.write_shards(docs[:100] + docs[-1:], QWEN,
                         os.path.join(tmp, 'qwen'), 'val')
    tq = d2l.TokenShards(os.path.join(tmp, 'qwen'), 'val')
    assert tq.dtype == np.uint32 and tq.eos_id == 151643 and tq.verify()
    say(f'Qwen3: {tq.dtype}, EOS {tq.eos_id}, {tq.n_tokens:,} tokens; '
        f'the fixture ends in {tq.doc(tq.n_docs - 1)[-3:].tolist()}')
for name, ts in (('train', SHARDS), ('val', VAL)):
    i = ts.n_docs - 7
    k, j, off = ts.locate(i)  # the resume cursor of document i
    assert np.array_equal(next(ts.iter_docs(start=i))[1], ts.shard(k)[
        off:ts.offsets(k)[j + 1]]) and ts.verify()
    say(f'{name}: {ts.n_docs:,} documents, {ts.n_tokens:,} tokens, '
        f'{ts.n_shards} shard(s), {ts.dtype}, EOS {ts.eos_id}, '
        f'vocabulary {ts.vocab_size:,}; verified')
say(json.dumps(SHARDS.manifest['format']))
```

Every invariant holds. The 2,001 documents become 2,029,682 tokens in 5
shards, and the fixture ends in its text and then EOS 151643 under Qwen3.
The registered training shard holds 100,000,084 tokens of 95,793
documents and the validation set 8,390,187 tokens, just over $2^{23}$,
both as `uint16` and both verified.

One check remains, and it is easy to skip. FineWeb-Edu is deduplicated
within each crawl dump but not across dumps, so the same page can sit in
validation under one dump and in training under another, and a validation
loss would then partly measure memorization. The builder's `val_dedup`
stage dropped validation documents that repeat a training document's text
or URL. What is left can be measured with the exact n-gram matching on
token ids of [Section 20.3](#sec_lm_dedup): hash every window of 50 tokens in
validation and in the training shard, and confirm each match of hashes on
the ids themselves.

<a id="tokenizers-leakage" name="tokenizers-leakage"></a>

```python
%%tab pytorch
stage = next(s for s in VAL.manifest['stages'] if s['name'] == 'val_dedup')
say(f"val_dedup: {stage['n_in']:,} validation documents in, "
    f"{stage['n_out']:,} out; dropped {stage['drops']}")
N = 50
tic = time.time()
v_ids = np.concatenate([np.asarray(VAL.shard(k)) for k in
                        range(VAL.n_shards)])
t_ids = np.asarray(SHARDS.shard(0))
hv, okv = d2l._rolling_ngram_hashes(v_ids, N, eos=0)
ht, okt = d2l._rolling_ngram_hashes(t_ids, N, eos=0)
t_pos = np.flatnonzero(okt)
order = np.argsort(ht[t_pos], kind='stable')
t_sorted = ht[t_pos][order]
j = np.minimum(np.searchsorted(t_sorted, hv), len(t_sorted) - 1)
starts = np.flatnonzero(okv & (t_sorted[j] == hv))
t_start = t_pos[order[j[starts]]]
span = np.arange(N)
same = (v_ids[starts[:, None] + span] == t_ids[t_start[:, None] + span]
        ).all(1)  # the hash match confirmed on the ids
starts = starts[same]
v_off = np.concatenate([[0], np.cumsum([VAL.shard(k).shape[0]
                                        for k in range(VAL.n_shards)])])
doc_starts = np.concatenate([VAL.offsets(k)[:-1].astype(np.int64)
                             + v_off[k] for k in range(VAL.n_shards)])
hit_doc = np.searchsorted(doc_starts, starts, 'right') - 1
hit_docs = np.unique(hit_doc)
cover = np.zeros(len(v_ids) + 1, np.int64)
np.add.at(cover, starts, 1)
np.add.at(cover, starts + N, -1)
covered = (np.cumsum(cover)[:-1] > 0).sum()
f_docs = len(hit_docs) / VAL.n_docs
say(f'{len(starts):,} validation 50-grams also in train-00000 '
    f'({SHARDS.shards[0]["n_docs"]:,} documents), {time.time() - tic:.0f}'
    f' s: {len(hit_docs):,} of {VAL.n_docs:,} validation documents '
    f'({f_docs:.2%}), {covered / VAL.n_tokens:.3%} of their tokens')
docs_of = collections.defaultdict(set)  # shared span -> its documents
for h, k in zip(hv[starts].tolist(), hit_doc.tolist()):
    docs_of[h].add(k)
first = {h: s for s, h in zip(starts[::-1], hv[starts][::-1].tolist())}
shown = []  # the most shared spans, one per group of documents
for h in sorted(docs_of, key=lambda h: (-len(docs_of[h]), first[h])):
    if not any(docs_of[h] & g for g in shown) and len(shown) < 3:
        shown.append(docs_of[h])
        s = first[h]
        say(f'{len(docs_of[h])} documents: '
            f'{R2_RAW.decode(v_ids[s:s + N].tolist())!r}'[:100])
if f_docs > 0.05:
    say('more than 5% of validation documents overlap: inspect the spans'
        ' above before reading this as boilerplate')
```

Of 14,277 validation candidates, 658 repeated a training document's text
and 164 its URL. After their removal, 211 of the 8,341 validation documents
(2.5%) still share a span of 50 tokens with the first training shard,
covering about a third of a percent of all validation tokens. The shared
spans, printed above as FineWeb-Edu text (ODC-By), are boilerplate: a
licence notice that appears in four documents,
the interface text of a presentation website, the reuse notice of an
article-metrics service. That residue is expected and small. It was
measured against one training shard of forty, and the whole training set
would find more of the same kind.

The chapter's work ends in a manifest. It records what the next chapter
reads, with its hash, its sources and processing stages, and the sizes of
the four artifacts.

<a id="tokenizers-chapter-manifest" name="tokenizers-chapter-manifest"></a>

```python
%%tab pytorch
M = d2l.CorpusManifest.load(os.path.join(SHARDS.root, 'manifest.json'))
say(f'{M.name} ({M.SCHEMA}), SHA-256 {M.sha256()[:16]}...')
src = M.sources[0]
say(pd.DataFrame([{k: src.get(k) for k in ('id', 'uri', 'revision',
                                           'license', 'n_docs')}]))
short = lambda files: ', '.join(f.split('/')[-1][:3] for f in files)
say(f"validation files {short(src['val_files'])}; train scope "
    f"{short(src['train_scope'])}; reserved {short(src['reserved'])}")
say(pd.DataFrame([{k: s.get(k) for k in ('name', 'n_in', 'n_out',
                                         'tokens_out', 'drops')}
                  for s in M.stages]).to_string(index=False))
say('tokenizer:', {k: v for k, v in M.tokenizer.items()
                   if k != 'specials'})
for key in R2_KEYS:
    if key not in d2l.DATA_HUB:
        say(f'{key}: pending')
        continue
    path = d2l.download_keyed(key)
    line = f'{key}: {os.path.getsize(path) / 1e6:,.2f} MB'
    if key == 'lm-fwedu-manifest-4b-v1':  # shards are fetched when read
        with open(path) as f:
            split = json.load(f)['splits']['train']
        gb = sum(s['bytes']['bin'] for s in split['shards']) / 1e9
        line += (f", listing {split['n_tokens']:,} tokens in "
                 f"{len(split['shards'])} shards ({gb:.1f} GB of .bin)")
    say(line)
```

The source is FineWeb-Edu's sample of 10 billion tokens at a pinned
revision: 5.8 million documents, split by bucket into validation and
training and shuffled. The forty training shards of $10^8$ tokens each
hold 4.0 billion tokens, 8 GB of ids, downloaded shard by shard when they
are first read. The last cell compares a normal build with the registered
results.

<a id="tokenizers-results" name="tokenizers-results"></a>

```python
%%tab pytorch
PARTS = {'tok-lm': TOKLM, 'tok-extend': TOKEXT}
if RERUN:  # the registered file holds both parts
    merged = dict(schema='d2l-tok-results/1', **PARTS)
    d2l.lm_save_rerun(RES_KEY + '.json', lambda p: write_json(p, merged))
    say(f'regenerated: {", ".join(sorted(RERUN))}' + (
      '; the other part is the registered one'
      if len(RERUN) < len(ARTIFACTS) else ''))
else:
    reg = RESULTS['tok-extend']['step0']
    diff = {k: max(abs(STEP0[k][c] - reg[k][c]) for c in
                   ('hindi_bpb', 'belebele_bpb', 'english_bpb'))
            for k in STEP0}
    say('small-LM runs: tokenizers, texts and byte counts equal to the '
        'registered runs')
    if SMALL:
        say('step 0: the small CPU path scores fewer texts than the '
            'registered results; not compared')
    else:
        say('step 0, largest bits-per-byte difference from the registered '
            'values:', {k: round(v, 4) for k, v in diff.items()})
        assert max(diff.values()) < 0.01
```

These shards are what [Section 21.1](24_chapter_lm-04-pretraining.md#sec_lm_data_path) streams into the
training of the reference model. The tokenizer they were cut with is now
frozen, with its strengths on English prose and its costs on Hindi and on
code, and the extension experiment showed how slowly a trained model
adapts to a new vocabulary. Whether a model should cut its text into
tokens before reading it at all is a question this part leaves open.

### Summary <a id="summary-6" name="summary-6"></a>

A tokenizer is a compressor fitted to its training text: English-centred
tokenizers need several times English's tokens for Hindi and Thai, and
giving small languages more weight in that text moves pieces to them. The
unigram model replaces BPE's merge order by piece probabilities that EM
estimates from forward-backward counts, with pruning; it segments by
Viterbi and can sample segmentations for subword regularization.
Tokenizers are compared in bits per byte, never in perplexity, and at T1
scale unigram against BPE moved a language's bits per byte by a few
percent, far less than token counts vary between languages. Compute per
byte is lowest where the elasticity of compression equals the vocabulary's
share of parameters, which favours larger vocabularies for larger models
and for multilingual text. Pieces can be added to a trained model, and a
decomposition initialization starts far ahead of random or mean rows, but
at T1 scale no extended model reached the unextended one within 150 steps.
The reference tokenizer (byte-level BPE, 32,768 pieces, EOS 0, no BOS) is
reproducible from its recorded inputs, and its verified shards are what
the next chapter trains on.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_lm_tok-bpb" name="ex_lm_tok-bpb"></a>**Same bits per byte, different perplexities.** Two models reach the
   same bits per byte on a text. Model A reports a perplexity of 20 per
   token and model B one of 40. Using [Eq. 20.6.2](#eq_lm_tok_bpb), which
   tokenizer covers more bytes per token, and by what factor? Check the
   relation against the table of the three small models in the
   subsection [Bits per Byte and the Choice of Algorithm](#subsec_lm_tok_bpb).

1. <a id="ex_lm_tok-cursor" name="ex_lm_tok-cursor"></a>**Resuming from a cursor.** Using `d2l.fwedu_shards('val')`, pick 100
   random document indices $i$. For each, check that `locate(i)` returns a
   cursor from which `iter_docs(start=i)` yields document $i$ first, with
   the same ids as `doc(i)`. Then check, without calling `verify`, that
   id 0 occurs in the validation shard exactly at the positions
   `offsets(k)[1:] - 1`. Which property of `write_shards` would each check
   catch if it broke?

1. <a id="ex_lm_tok-vstar" name="ex_lm_tok-vstar"></a>**The vocabulary of a larger model.** A model has
   $A = 7 \times 10^9$ non-embedding parameters, width $d = 4{,}096$ and
   tied embeddings, and its tokenizer's elasticity of compression is about
   0.08 near the optimum.
    1. Use [Eq. 20.6.3](#eq_lm_tok_vstar) to find $V^\ast$. How much compute per
       byte would a vocabulary of 32,000 cost relative to $V^\ast$, if
       $\varepsilon$ stays at 0.08 between the two?
    1. Suppose instead that the cost that matters is memory, the number
       of parameters, and that the embeddings are untied, so the
       vocabulary contributes $2Vd$. Redo the derivation. How does $V^\ast$
       change?

1. <a id="ex_lm_tok-em" name="ex_lm_tok-em"></a>**EM never lowers the likelihood.** Show that a round of
   [Eq. 20.6.1](#eq_lm_tok_em) never decreases $\sum\_w c\_w \log P(w)$. Write
   $\log P(w)$ as $\log \sum\_{\mathbf{s}} q(\mathbf{s}) P(\mathbf{s}) /
   q(\mathbf{s})$ with $q$ the posterior over segmentations under the old
   probabilities, apply Jensen's inequality, and show that the M-step
   maximizes the resulting lower bound, which equals the old
   log-likelihood at the old probabilities. Where does the argument use
   the fact that every segmentation is a product of piece probabilities?

1. <a id="ex_lm_tok-split" name="ex_lm_tok-split"></a>[code] **The split rule and Hindi.** Change `R2_SPLIT_REGEX` so that a
   run of letters keeps its combining marks (`[\p{L}\p{M}]+` in place of
   `\p{L}+`), retrain the byte-level BPE at $\alpha = 0$, and measure the
   premium of every language on Belebele. How much of the gap between the
   byte-level BPE's Hindi premium (1.77) and SentencePiece BPE's (1.32)
   does the split rule explain? Which other languages move, and why?

1. <a id="ex_lm_tok-digits" name="ex_lm_tok-digits"></a>[code] **Digits and arithmetic.** Count how the numbers of a passage of
   your own are cut by GPT-2's tokenizer, `o200k_base` and the reference
   tokenizer: how many distinct segmentations do numbers of the same
   length receive? Then score 200 additions of two three-digit numbers
   with `d2l.score_choices` on Qwen3-0.6B-Base, choosing between the true
   sum and three sums that differ from it in one digit, once with the
   numbers written normally and once with spaces between their digits.
   Qwen3 cuts digits singly either way: what changes in its input, and
   does the accuracy change? What would you predict for a model whose
   tokenizer cuts 12345678 as `123|45|678`?

1. <a id="ex_lm_tok-npieces" name="ex_lm_tok-npieces"></a>[code] **How many new pieces?** Repeat the extension with 1,024, 4,096
   and 8,192 new Hindi pieces, all with the decomposition initialization
   and the two-phase recipe. Before running, predict the Hindi bytes per
   token, the Hindi bits per byte after 150 steps and the English bits per
   byte for each. Do more pieces always help within this budget? (A GPU
   with about 16 GB, roughly 15 minutes.)

1. <a id="ex_lm_tok-onephase" name="ex_lm_tok-onephase"></a>[code] **One phase or two.** Replace the two-phase recipe by a single
   phase in which every parameter trains for 150 steps at $10^{-4}$, a
   rate usual for fine-tuning, with the same warmup and cosine decay. Run
   the control and the decomposition arm and record Hindi and English
   bits per byte every 10 steps. Before running, predict what happens to
   the control, which has nothing new to learn. Then compare the gap
   between the decomposition arm and the control at step 150 under both
   recipes. Which recipe makes the extension look better, and which
   comparison would you trust? (A GPU with about 16 GB, roughly 10
   minutes.)

1. <a id="ex_lm_tok-merges" name="ex_lm_tok-merges"></a>**Extension by merges.** The extension of
   [Extending a Trained Vocabulary](#subsec_lm_tok_extend) appends whole pieces as added tokens,
   which the tokenizer matches before its own segmentation. Instead, add
   the Hindi BPE's merges to Qwen3's merge table, so that the extended
   tokenizer is a BPE in which every new piece is built by merges. What
   must be true of the new merges' order and of the split rule for this to
   work? Compare how the two extended tokenizers cut text that mixes Hindi
   and English, such as a Hindi sentence with an English product name, and
   say which behaviour you would want.
