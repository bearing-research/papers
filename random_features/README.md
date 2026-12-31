# Random Features for Large-Scale Kernel Machines, rebuilt

*Random Features for Large-Scale Kernel Machines* (Rahimi and Recht, NeurIPS 2007,
[paper](https://proceedings.neurips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html)):
a kernel machine looks at every pair of rows, so half a million rows are out of its reach. Give each
row some new columns made at random, and a plain straight-line method on them does much of the same.
Here are the paper's two kinds of random columns, waves and grids, in NumPy and SciPy, against the
kernels they stand in for and against what people use today.

The first run downloads 84 MB. The rest takes about an hour on four cores.

![Errors on new patches of forest, with more grids and with more forest to learn from](results/2.png)

## What came out

| | The paper | Here |
|---|---|---|
| The largest miss, with 100 times as many columns | 10 times smaller, in theory | about 10 times smaller |
| Learning, against the kernel itself | 22 to 106 times as fast on the larger data | 55 to 356 times |
| Accuracy, against the kernel itself | level or ahead | 0.4 to 2.4 points behind |
| Half a million patches of forest, waves and grids | 11.6 and 2.2% wrong | 13.1 and 3.5% wrong |
| Twice as much forest to learn from | up to 40% fewer errors | 22 to 26% fewer |

- **It is as fast as promised,** on the larger data. With 7,400 rows it is only 5 times as fast.
- **It is not quite as accurate.** Next to always answering the average, it keeps 98% of what the
  kernel gains on computer use, 93% on forests, 82% on incomes and 77% on house prices.
- **Which kind to use is less clear than in the paper.** It has waves ahead on smooth problems. Here
  grids are ahead on two of those as well, and far ahead on the forests.
- **Boosted trees** *(not in the paper)* do better on all four kinds of data. On the forests they
  get 2.2% wrong, and the grids of 2007 3.5%.

Not tested: the paper's data on attacks on a computer network, with 4.9 million rows.

## What it shows

- **`# @fetch`** keeps the downloads, and `# @timeout` gives the long cells their time.
- **Caching.** The choice of settings takes the longest and is stored. Change a figure or a claim,
  and nothing is learned again.

## Data

Computer activity and 1990 census house prices from
[Delve](https://www.cs.toronto.edu/~delve/data/datasets.html).
[Adult](https://doi.org/10.24432/C5XW20) of Becker and Kohavi, and
[Covertype](https://doi.org/10.24432/C50K5N) of Blackard (both CC BY 4.0). All from copies on
Hugging Face.
