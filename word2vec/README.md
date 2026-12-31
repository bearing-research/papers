# Distributed Representations of Words and Phrases, rebuilt

*Distributed Representations of Words and Phrases and their Compositionality* (Mikolov, Sutskever,
Chen, Corrado and Dean, NeurIPS 2013, [arXiv:1310.4546](https://arxiv.org/abs/1310.4546)), known by
its program, word2vec: give every word a short row of numbers, so that *king − man + woman* lands
near *queen*. Here are its tricks in a page of Python, learned from 20 million words of Wikipedia in
a few minutes each.

The first run downloads 420 MB. The rest takes about an hour on four cores.

![Questions answered right by each way to learn, with and without the frequent words](results/1.png)

## What came out

The paper learned from a billion words of news, which are not public. This text is fifty times
shorter, so the scores are lower, and the question is only which way is better.

| Questions answered right | The paper | Here |
|---|---|---|
| 5 false words | 59% | 29.0% |
| 15 false words | 61% | 30.4% |
| The tree | 47% | 28.9% |
| Noise contrast, 5 false words | 53% | 31.8% |

- **More text is what counts.** Each doubling, from 2.4 to 20 million words, adds
  more than another way to learn does.
- **On a short text the ways hardly differ,** and noise contrast, which the paper beats, is a little
  ahead.
- **Skipping frequent words** makes learning about twice as fast, for a point or two more or less.
  The paper's own bar for it leaves too little of a short text.
- **The famous power 3/4** beats even odds by far, but is no better than plain frequency here.
- **Phrases need more text.** At best 4% of the questions about them are answered right.
- **Counting does well too** *(not in the paper)*: 38.6% on the questions about frequent words,
  where five false words get 39.7 and fifteen get 47.4%.
  [Levy, Goldberg and Dagan](https://aclanthology.org/Q15-1016/) showed in 2015 how close the two
  can be.

## What it shows

- **Fast code in a cell.** Learning is one loop in [Numba](https://numba.pydata.org) that uses every
  core.
- **`# @fetch`** keeps the downloads, and `# @timeout` gives the long cells their time.
- **Caching.** The text and each set of vectors are stored results. Change a claim or a figure, and
  nothing is learned again.

## Data

English articles of [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), November 2023,
by its authors (CC BY-SA 4.0). The questions come with the
[authors' code](https://github.com/tmikolov/word2vec).
