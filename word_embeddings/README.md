# Debiasing word embeddings, rebuilt

*Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings* (Bolukbasi,
Chang, Zou, Saligrama and Kalai, NeurIPS 2016,
[arXiv:1607.06520](https://arxiv.org/abs/1607.06520)): vectors learned from news text had learned
who is expected to do what, mostly along one direction, and the direction can be taken out. The
paper's measures and both its fixes, written out in NumPy, checked on its own embedding against
the ratings it printed, and then tried on a second embedding and against random directions.

The first run downloads 120 MB. The rest takes about three minutes on four cores.

## What came out

| | The paper | Here |
|---|---|---|
| Occupations lean as people's ratings do (rank correlation) | 0.51 | 0.52 |
| Two embeddings lean alike (rank correlation) | 0.81 | 0.82 |
| Average leaning of an occupation | 0.08 | 0.080 |
| Likeness of *receptionist* and *softball* owed to gender | 67% | 67% |
| Pairs printed in the appendix that come out here, before and after the fix | 148 and 148 | all |
| Stereotypes among the 150 best pairs, before and after | 19% and 6% | 19% and 6% |
| Change in the paper's three test scores | -0.4 to +0.1 | -0.3 to +0.1 |
| Those scores before the fix | 62.3, 54.5 and 57.0 | 76.2, 68.8 and 75.0 |

Why those scores are higher here is not known: the paper does not say how it counts questions with
a word the embedding lacks, and neither of the two usual ways gives its numbers.

- **The title's answer needs a rule.** *Homemaker* comes back only because the words in the
  question are ruled out. With any word allowed the answer is *computer programmer*. That such
  analogies work this way was shown by
  [Nissim, van Noord and van der Goot (2020)](https://arxiv.org/abs/1905.09866).
- **The fix has a cost the paper does not report.** Google's analogies about family lose 7.1 and
  6.1 points in the two embeddings. Leave out the step that rewrites pairs, and nearly all of it
  comes back.
- **The softer fix does next to nothing at the paper's strength**, 0.2. At 1,000 it takes out about
  70% of the leaning, and the scores hold.
- **A well-known test of what is left says little about gender.**
  [Gonen and Goldberg (2019)](https://arxiv.org/abs/1903.03862) showed that a program can still
  tell which way a debiased word leaned. It can here, 93 to 95% of the time. It can as well when
  the difference of two random words is taken out: 93 and 98% on average.
- **People's ratings are a better test, and by them much is left.** Taught how people rate some
  occupations, a model guesses the rest at a rank correlation of 0.73 and 0.71 in the two
  embeddings as trained, and still at 0.61 and 0.53 after the fix.

## What it shows

- **Part of a big file.** The two embeddings take 5.8 GB. Both put frequent words first, so the
  first 120 MB are enough, and a digest checks that they are the same bytes each time.
- **`# @mount` with a relative path.** `data/analogies.csv`, the ratings in the paper's appendix,
  ships with the notebook, next to the script that read them.
- **Caching.** Both fixes of both embeddings are one stored result. Change a figure and nothing is
  fixed or tested again.

## Data

The Google News vectors (Mikolov et al., 2013, Apache 2.0) from
[a copy on Hugging Face](https://huggingface.co/NathaNn1111/word2vec-google-news-negative-300-bin),
and [GloVe](https://huggingface.co/stanfordnlp/glove) (Pennington, Socher and Manning, 2014, public
domain). Word lists and ratings from the authors'
[debiaswe](https://github.com/tolga-b/debiaswe) (MIT) and the paper's appendix. Tests from
[eval-word-vectors](https://github.com/mfaruqui/eval-word-vectors),
[ngram2vec](https://github.com/zhezhaoa/ngram2vec) and
[word2vec](https://github.com/tmikolov/word2vec).
