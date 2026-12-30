# LIME, rebuilt

Marco Tulio Ribeiro, Sameer Singh and Carlos Guestrin, KDD 2016
([paper](https://arxiv.org/abs/1602.04938)).

A model says that a review is a bad one. Why? *"Why Should I Trust You?": Explaining the
Predictions of Any Classifier* answers for one prediction at a time, and for any model, as it only
asks the model questions. It leaves out words at random, looks at how the answers change, and fits
a simple line to them. The words with the most weight in that line are the explanation. The
method, LIME, became one of the most used ways to explain a model.

This notebook writes LIME and its rivals in a few lines each, repeats the paper's tests on its
data, and then asks what the paper did not: whether simpler ways do as well, and how much better a
perfect explanation could do.

**What came out**

- LIME finds 91 to 92% of the words that a sparse regression used, as the paper says. For a
  decision tree it finds 86 to 88%, not 97%. In about one review of ten the tree gives the same
  answer whatever is left out, and LIME has no words to show. The authors' code then returns the
  whole review and counts it as found. Counted so, it is 97% here too.
- One small change finds all of a regression's words: let the line fit its own constant, as the
  authors' later package does. So does something simpler, taking out one word at a time. For a
  tree that finds only 58 to 68%.
- On reviews of kitchen things, which the paper does not report, one of its rivals finds more than
  LIME: Parzen has 98% of a regression's words and 92% of a tree's, LIME 87 and 82%.
- With LIME, a user can tell which predictions to trust: F1 of 94 to 97, as in the paper. But most
  predictions deserve trust, and a user who trusts all of them has 89 to 96.
- With ten explanations of each, a user of LIME picks the better of two models 66 to 74% of the
  time, and the paper has 65 to 72%. That is about as good as explanations can do here. A user
  who knows exactly which predictions hang on the misleading words is right 68 to 72% of the time.
  For a forest, adding up its own importances does a little better, 73 to 78%.
- Two runs of LIME do not give quite the same words. With 15,000 samples they share about 9 of 10,
  and 8 for the nearest-neighbor model on books. With 5,000 it is 7 to 9.
- A model that is right on 94% of newsgroup posts is right on 55% of web pages about the same two
  subjects, and the words LIME shows say why: *writes*, *In*, *article*, *Re*. Without headers and
  quotes the model shows better words, and is right on only 57% of the pages.

That LIME's words change from run to run, and depend on how it is set, has been studied by
[Alvarez-Melis and Jaakkola (2018)](https://arxiv.org/abs/1806.08049) and
[Garreau and von Luxburg (2020)](https://arxiv.org/abs/2001.03447), among others.

Press **Run All**. The first run downloads 108 MB. The rest takes about 30 minutes on four cores.
