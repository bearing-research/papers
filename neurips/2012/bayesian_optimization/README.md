# Practical Bayesian Optimization, rebuilt

*Practical Bayesian Optimization of Machine Learning Algorithms* (Snoek, Larochelle and Adams,
NeurIPS 2012, [arXiv:1206.2944](https://arxiv.org/abs/1206.2944)): let a small statistical model
choose which settings to try next. The method in NumPy and SciPy, its rivals, and the paper's first
two tests, with many more searches than one could afford if each try had to learn anew.

The first run downloads 10 MB. The rest takes about 40 minutes on four cores.

![The best result so far, try by try and by the clock](results/1.png)

## What came out

The best result so far, averaged over 100 searches on the Branin-Hoo function, whose lowest value is
0.398, and over 60 for the error of logistic regression on digits:

| | Branin-Hoo, 10 tries | 20 | 50 | Digits, 10 tries | 20 | 60 |
|---|---|---|---|---|---|---|
| The paper's method | 2.73 | 0.55 | 0.40 | 8.74% | 8.29% | 8.22% |
| With one best guess of its own settings | 3.53 | 0.56 | 0.41 | 8.66% | 8.28% | 8.22% |
| Tree-Parzen | 5.94 | 2.52 | 1.03 | 8.81% | 8.48% | 8.25% |
| By chance | 5.94 | 2.52 | 1.46 | 8.81% | 8.48% | 8.29% |

- **Averaging over the belief's own settings gains nothing certain.** On Branin-Hoo it is ahead in
  the first ten tries, but by too little to tell from chance, and on digits there is no gap.
- **It needs about half the tries of the tree-Parzen method**: under half on Branin-Hoo, and 32 in
  place of 60 on digits, two more than the mark allowed. That method starts with 20 tries by chance,
  which costs it much in so short a search.
- **Minding the clock pays.** After a minute and a half of learning, counting the seconds of each
  try gives 8.22% in place of 8.36%.
- **Three at once are about twice as fast**: 1.2 minutes in place of 2.4. They need a third of the
  rounds, 9 in place of 29, but each round waits for its slowest try.
- **It beats twice as many tries by chance**, clearly on Branin-Hoo (0.40 against 0.89) and barely
  on digits (8.22 against 8.26%).
- **The paper's kernel is no better than the usual one** on digits.

Not tested: the topics of Wikipedia and the search for motifs in DNA, whose tables of results could
not be downloaded, and the network for photos, whose nine settings would take days.

## What it shows

- **Work out the grid once, search it a thousand times.** All 2,160 settings are one stored result,
  and every search reads from it.
- **Many processes in one cell.** The searches run four at a time with `joblib`.
- **Caching.** Change a figure, a claim or a way to search, and the grid stays.

## Data

[MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges. Branin-Hoo is a
formula.
