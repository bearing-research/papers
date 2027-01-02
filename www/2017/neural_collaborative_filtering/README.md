# Neural Collaborative Filtering, rebuilt

*Neural Collaborative Filtering* (He, Liao, Zhang, Nie, Hu and Chua, WWW 2017,
[arXiv:1708.05031](https://arxiv.org/abs/1708.05031)): to guess which film somebody will like, let a
network combine what is known of the person and the film, in place of a plain multiplication. The
paper's three networks in JAX, and four earlier ways in numba, on the paper's own split of a million
ratings.

The first run downloads 24 MB and its packages. It takes about an hour on four cores.

![Seven ways at four sizes, ranked among 100 films and among all](results/1.png)

## What came out

Of each person's films the last one is left out, and ranked among 99 they never rated. "Hits" is how
often it comes in the first ten:

| Way | 8 factors | 16 | 32 | 64 |
|---|---|---|---|---|
| **NeuMF, the joined network** | 0.669 | 0.698 | 0.708 | 0.715 |
| NeuMF in the paper | 0.684 | 0.707 | 0.726 | 0.730 |
| GMF | 0.634 | 0.688 | 0.689 | 0.704 |
| MLP | 0.658 | 0.679 | 0.682 | 0.685 |
| BPR | 0.639 | 0.681 | 0.691 | 0.695 |
| eALS | 0.629 | 0.669 | 0.704 | 0.701 |
| Plain product | 0.651 | 0.688 | 0.717 | 0.720 |
| **Plain product, three times the factors** | **0.711** | **0.721** | **0.718** | **0.722** |

- **The joined network is ahead of the earlier methods the paper used** at every size, by 0.004 to
  0.03. It comes within 0.02 of the paper's numbers.
- **A plain product beats it.** It has "seen or not" as its goal, eight unseen films for each seen
  one, and settings chosen on films held back. NeuMF holds three lists for each person where the
  product holds one, so the fair rival has three times the factors.
  [Rendle and others](https://arxiv.org/abs/2005.09683) showed this in 2020.
- **More layers help** up to three: hits rise from 0.646 to 0.679 with 16 factors. A fourth adds
  nothing there and a little with 32. Layers that do not bend are no better than popularity, 0.45.
- **Unseen films:** six for each one seen do best, and one is too few (0.702 and 0.660), as in the
  paper.
- **Starting NeuMF from its two halves**, learned first, helps at three of the four sizes among 100
  films, and at only two when all films are ranked.
- **Ranked among all films**, which [Krichene and Rendle](https://doi.org/10.1145/3394486.3403226)
  ask for, the larger plain product is ahead again: 0.087 to 0.096, and 0.076 to 0.090 for NeuMF.
  With 64 factors eALS, from 2016, is ahead of NeuMF too.
- **A hint is easily given.** In a first version the films called "not rated" never included the one
  left out. NeuMF then came out at 0.724 with 64 factors, in place of 0.715.

## What it shows

- **Old and new ways on one footing.** The same films, the same split, and settings chosen on a film
  held back from each person, which no way learns from.
- **Numba and JAX side by side.** A million ratings with eight unseen films each take half a second
  a round.
- **Caching.** Each comparison reads the networks already taught.

## Data

[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/), of GroupLens, as
[split by the paper's authors](https://github.com/hexiangnan/neural_collaborative_filtering).
