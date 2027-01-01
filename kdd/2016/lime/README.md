# LIME, rebuilt

*"Why Should I Trust You?": Explaining the Predictions of Any Classifier* (Ribeiro, Singh and
Guestrin, KDD 2016, [arXiv:1602.04938](https://arxiv.org/abs/1602.04938)): to explain one
prediction of any model, leave out words at random, ask the model each time, and fit a simple line
to the answers. LIME and the rivals it was compared with, written out in NumPy, tested again on the
paper's data, and then against simpler ways that the paper did not try.

The first run downloads 108 MB. The rest takes about 30 minutes on four cores.

## What came out

| | LIME, the paper | LIME, here | Its best rival in the paper, here | Not in the paper |
|---|---|---|---|---|
| Words of a regression found, books | 92.1% | 92.4% | greedy 63.7% | one word out: 100% |
| Words of a regression found, DVDs | 90.2% | 91.2% | greedy 76.0% | one word out: 100% |
| Words of a tree found, books | 97.0% | 86.3% | Parzen 80.4% | one word out: 58.3% |
| Words of a tree found, DVDs | 97.8% | 87.6% | Parzen 83.4% | one word out: 68.1% |
| Which predictions to trust, F1 | 91.8 to 96.7 | 93.6 to 97.1 | Parzen 84.1 to 91.1 | trust all: 89.1 to 95.7 |
| Better of two models, ten seen, books | 68% | 69% | greedy 68% | importances: 73% |
| Better of two models, ten seen, DVDs | 72% | 74% | greedy 54% | importances: 78% |
| Newsgroup posts right, and web pages | 94.0%, 57.3% | 93.9%, 54.9% | | |

- **The 97% for trees counts silence as a hit.** In about one review of ten the tree gives the same
  answer whatever is left out, and LIME has no words to show. The authors' code then returns the
  whole review. Counted that way, it is 97% here too.
- **Let the line fit its own constant**, as the authors' later package does, and LIME finds every
  word that a regression used.
- **Simple ways do well.** Taking out one word at a time finds all of a regression's words, but only
  58 to 68% of a tree's. For choosing between two forests, their own importances do as well as
  LIME.
- **A perfect explanation would not do better.** A user who knows exactly which predictions hang on
  the misleading words picks the better of two models 68 to 72% of the time.
- **On kitchen things Parzen beats LIME.** The paper does not report these reviews. Parzen finds 98%
  of a regression's words and 92% of a tree's there, LIME 87 and 82%.
- **Trusting everything is a strong rival.** Most predictions deserve trust. LIME is 1 to 5 points
  of F1 above a user who trusts them all.
- **Ask twice.** Two runs with 15,000 samples share about 9 of 10 words, and with 5,000 between 7
  and 9.

Not tested: the experiments with people, and images.

## What it shows

- **Models as functions.** A model is a function from texts to chances, made in one cell and asked
  in others, so any model can be explained.
- **`# @fetch`** keeps the downloads, and `# @timeout` gives the long tests their time.
- **Caching.** The tests are stored results. Change a figure or a claim and nothing runs again.

## Data

The [Multi-Domain Sentiment Dataset](https://www.cs.jhu.edu/~mdredze/datasets/sentiment/) of
Blitzer, Dredze and Pereira (ACL 2007), from a copy on Hugging Face. The 20 Newsgroups posts, from
scikit-learn's copy. The web pages from the
[authors' code](https://github.com/marcotcr/lime-experiments). Google's word2vec vectors.
