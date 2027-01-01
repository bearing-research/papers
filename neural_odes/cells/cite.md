## Use it

- **Use it for its memory, or to bend clouds of points.** Both work here as the paper says. To read
  digits, a residual network did better, and one block used six times did as well.
- **Mind the tolerance.** It is a dial between time and error, and a network can come to depend on
  the solver it learned with ([Ott and others, 2021](https://arxiv.org/abs/2007.15386)). Try a
  stricter one before you trust a result.
- **Try a few even steps once it has learned.** Here two did as well as the solver, with a quarter
  of the looks.
- **Learn from more than one start.** For spirals the start alone decided between a good result and
  a bad one.
- **Ready-made.** [`diffrax`](https://github.com/patrick-kidger/diffrax) for JAX and the authors'
  [`torchdiffeq`](https://github.com/rtqichen/torchdiffeq) for PyTorch.
- **Cite the paper** for the idea: Chen, Rubanova, Bettencourt and Duvenaud, *Neural Ordinary
  Differential Equations*, NeurIPS 2018. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges. The
shapes and the spirals are drawn by the notebook.*
