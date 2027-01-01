# Neural Ordinary Differential Equations, rebuilt

*Neural Ordinary Differential Equations* (Chen, Rubanova, Bettencourt and Duvenaud, NeurIPS 2018,
[arXiv:1806.07366](https://arxiv.org/abs/1806.07366)): do away with layers, learn how things should
move at each moment, and let a solver work out where they end up. The solver and the way back
through it in JAX, and the paper's three uses: reading digits, bending clouds of points, and
foretelling spirals.

The first run downloads 12 MB. The rest takes about two and a half hours on four
cores.

![The shapes, as each way makes them](results/2.png)

## What came out

Reading digits, as the average of three starts:

| | Weights | Wrong, % | The paper: weights | The paper: wrong, % |
|---|---|---|---|---|
| A residual network | 121,258 | 0.92 | 600,000 | 0.41 |
| The flow | 28,458 | 1.20 | 220,000 | 0.42 |
| One block, used six times | 28,458 | 1.19 | | |

How far off spirals are foretold, as the average of three starts:

| | 30 points seen | 50 | 100 |
|---|---|---|---|
| The paper: the flow | 0.16 | 0.15 | 0.13 |
| The paper: a recurrent network | 0.39 | 0.32 | 0.18 |
| Here, at places met in learning: the flow | 1.11 | 0.40 | 1.74 |
| Here, at places met in learning: a recurrent network | 1.16 | 1.02 | 0.26 |
| Here, at all places: the flow | 2.07 | 1.70 | 2.02 |
| Here, at all places: a recurrent network | 2.04 | 2.23 | 2.19 |

- **Memory that does not grow: yes.** To learn through the adjoint takes 44 MB, whether the solver
  takes 19 looks or 93. To go back through the steps takes 219 MB for 2 of them and 2,388 for 32.
- **Error for time: yes.** From the loosest to the strictest tolerance the end is off by about
  150 times less, for 4.8 times the time. The share of digits read wrong stays the same.
- **With a quarter of the weights it reads digits a little worse**, 1.20% wrong against 0.92%. And
  it is the sharing that saves the weights, not the flow: one block used six times does as well.
- **After learning, the solver can go.** Two even steps, with 8 looks in place of 31, read digits
  just as well. One step is too few.
- **The way back takes as many looks as the way there**, in the middle of fifteen counts, not 0.8
  times as many. At two of the five tolerances it takes about three quarters as many, at the others
  as many or a few more.
- **Small flows bend clouds better than small stacks of layers.** With 2 or 8 at a time the flow is
  nearer for all three shapes. With 32 the layers are nearer for two of the three.
- **For circles and moons it is a draw.** The moons come out the same. For the circles the flow did
  better from one start and worse from the other.
- **Spirals depend on the start.** The flow was ahead by far from 50 points and behind by far from
  100, and both ways are much farther off than in the paper. From the start alone, the flow's error
  from 30 points goes from 0.2 to 2.6. Smaller steps and three times as many of them did not cure
  that: tried outside the notebook, on other spirals and from 100 points, one start of four came to
  0.17 and the others to between 1.1 and 1.9.

Not tested: a network for digits that learns by going back through the solver's steps, which the
paper has in its first table, and the times of events, which it shows without a number.

## What it shows

- **A solver in one cell, used by all.** The same few lines read digits, bend clouds and follow
  spirals, each with its own slope.
- **`# @timeout`** gives the long tests their time, and **`# @fetch`** keeps the downloads.
- **Caching.** Change a figure or a claim and nothing learns again.

## Data

[MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges. The shapes and
the spirals are drawn by the notebook.
