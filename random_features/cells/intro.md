# Random Features for Large-Scale Kernel Machines, rebuilt

Ali Rahimi and Benjamin Recht, NeurIPS 2007
([paper](https://proceedings.neurips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html)).
It won the conference's Test of Time award ten years later.

Kernel machines can learn almost any curve, but they look at every pair of rows. With half a million
rows that is out of reach. *Random Features for Large-Scale Kernel Machines* found a way round. Give
each row some new columns made at random, and a plain straight-line method on those columns does
nearly the same.

This notebook writes the paper's two kinds of random columns out in NumPy and SciPy, *waves* and
*grids*. It puts them against the kernels they stand in for, and against what people use today.

**What came out**

- The random columns come as close to the kernel as the theory says. A hundred times as many of them
  make the largest miss ten times smaller.
- They learn 62 to 222 times as fast as the kernel itself, on three kinds of data with 20,000 rows
  or more.
- They are nearly as accurate, not quite. With as many columns as in the paper, the better kind is
  0.4 to 0.6 points behind on computer use and house prices, and 1.9 to 2.4 on incomes and forests.
  In the paper they are level or ahead, but of support vector machines, and some of those numbers
  come from earlier work.
- Using them on a new row is 35 to 152 times as fast on three kinds of data. On the smallest it is
  only 3 times.
- Told what grows on half a million patches of forest, waves get 13.1% of new patches wrong and
  grids 3.5%. The paper has 11.6 and 2.2%. Elsewhere it is less clear cut: grids are also better on
  computer use and house prices, where the paper has waves ahead.
- More forest keeps helping. Each doubling cuts the errors by 22 to 26%.
- Against today's boosted trees *(not in the paper)* they lose on three kinds of data, by 0.4 to 3.1
  points. On the forests they win, with 3.5% wrong against 4.8%.

Not tested: the paper's fifth kind of data, on attacks on a computer network, with 4.9 million rows.

Press **Run All**. The first run downloads 84 MB. The rest takes about 35 minutes on four cores.
