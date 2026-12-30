## Use it

- **Your own model.** `lime(model, words, count)` explains one text. `model` takes a sparse matrix
  with a row for each text and a column for each word, and returns the chance of one answer for
  each row. `words` are the columns that this text has, `count` is how many there are. Back come
  the words, their weights and the constant.
- **Look for the empty answer.** When a model does not change its mind whatever is left out, there
  is nothing to explain. Say so, and do not show ten words anyway.
- **Ask twice.** Run it with two random seeds. A word that is in one explanation and not in the
  other is not worth a story.
- **Try one word out first.** For a model that adds up its words it finds the ones that count, with
  as many questions as the text has words. Where words work together, as in a tree, it misses some.
- **Cite the paper** for the method: Ribeiro, Singh and Guestrin, *"Why Should I Trust You?":
  Explaining the Predictions of Any Classifier*, KDD 2016. Cite this notebook for the check.

*Data: the [Multi-Domain Sentiment Dataset](https://www.cs.jhu.edu/~mdredze/datasets/sentiment/)
of Blitzer, Dredze and Pereira (ACL 2007), from a copy on Hugging Face; the 20 Newsgroups posts,
from scikit-learn's copy; the web pages from the
[authors' code](https://github.com/marcotcr/lime-experiments); and Google's word2vec vectors.*
