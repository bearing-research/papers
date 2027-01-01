# Practical Bayesian Optimization, rebuilt

*Practical Bayesian Optimization of Machine Learning Algorithms* (Snoek, Larochelle and Adams,
NeurIPS 2012, [arXiv:1206.2944](https://arxiv.org/abs/1206.2944)): let a small statistical model
choose which settings to try next. The method in NumPy and SciPy, its rivals, and four of the
paper's five tests, with many more searches than one could afford if each try had to learn anew.

The first run downloads 10 MB. The rest takes about an hour on four cores.

![The best result so far, try by try and by the clock](results/1.png)

## What came out

The best result so far, averaged over 100 searches on the Branin-Hoo function, whose lowest value is
0.398, and over 60 for the error of logistic regression on digits:

| | Branin-Hoo, 10 tries | 20 | 50 | Digits, 10 tries | 20 | 60 |
|---|---|---|---|---|---|---|
| The paper's method | 2.73 | 0.55 | 0.40 | 8.62% | 8.32% | 8.22% |
| With one best guess of its own settings | 3.53 | 0.56 | 0.41 | 8.67% | 8.30% | 8.21% |
| Tree-Parzen | 5.94 | 2.52 | 1.03 | 8.64% | 8.45% | 8.25% |
| By chance | 5.94 | 2.52 | 1.46 | 8.64% | 8.45% | 8.30% |

And over 100 searches of the paper's own two tables, whose lowest results are 1266.2 and 24.11%:

| | Topics, 10 tries | 20 | 50 | Motifs, 20 tries | 50 | 100 |
|---|---|---|---|---|---|---|
| The paper's method | 1282.2 | 1267.4 | 1266.2 | 24.67% | 24.17% | 24.11% |
| With the usual kernel | | | | 24.58% | 24.15% | 24.11% |
| By chance | 1289.8 | 1277.0 | 1270.6 | 24.89% | 24.43% | 24.28% |

- **On the paper's own model of topics it does what the paper says.** Half of the searches find the
  best of 288 settings within 16 tries, and all of them within 50. By chance that takes 144.
- **The paper's kernel is no better than the usual one**, on motifs, where the paper found it
  clearly ahead, or on digits. The usual one is given a length for each setting here, as in the
  paper's better version of it.
- **Averaging over the belief's own settings gains nothing certain.** On Branin-Hoo it is ahead in
  the first ten tries, but by too little to tell from chance. On digits and topics there is no gap.
- **It needs about half the tries of the tree-Parzen method**: under half on Branin-Hoo, and 32 in
  place of 60 on digits, two more than the mark allowed. That method starts with 20 tries by chance,
  which costs it much in so short a search.
- **Minding the clock pays.** After a minute and a half of learning, counting the seconds of each
  try gives 8.23% in place of 8.47% on digits. On motifs it is ahead after four hours and level
  after nine. On topics it makes no certain difference.
- **Three at once need under half the rounds**, 12 in place of 30, but each round waits for its
  slowest try. So they take 1.6 minutes in place of 2.9, a little more than half.
- **It beats twice as many tries by chance**, clearly on Branin-Hoo (0.40 against 0.89) and barely
  on digits (8.22 against 8.26%).

Not tested: the network for photos, whose nine settings would take days.

## What it shows

- **Work out the grid once, search it a thousand times.** All 2,160 settings are one stored result,
  and every search reads from it.
- **Many processes in one cell.** The searches run four at a time with `joblib`.
- **Caching.** Change a figure, a claim or a way to search, and the grid stays.

## Data

[MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges. Branin-Hoo is a
formula. The results for topics and motifs were worked out by the paper's authors, and are read from
[HPOlib](https://github.com/automl/HPOlib) of Eggensperger, Feurer and others.
