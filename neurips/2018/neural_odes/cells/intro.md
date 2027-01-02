# Neural Ordinary Differential Equations, rebuilt

Ricky Chen, Yulia Rubanova, Jesse Bettencourt and David Duvenaud, NeurIPS 2018
([paper](https://arxiv.org/abs/1806.07366)).

A network has layers. *Neural Ordinary Differential Equations* does away with them: it learns how
things should move at each moment, and a solver for differential equations works out where they end
up. The paper won one of the conference's best paper awards.

This notebook writes the solver and the way back through it in JAX, and tries the three uses the
paper has for it: reading digits, bending clouds of points into other shapes, and foretelling where
a spiral goes next.

**What came out**

- **Its memory does not grow.** Learning through the adjoint takes 44 MB, whether the solver takes
  few steps or many, and a looser tolerance buys time for error. Both as the paper says.
- **It reads digits a little worse than a residual network**, 1.20% wrong against 0.92%, with a
  quarter of the weights. One block used six times does as well with as few.
- **After learning, the solver can go.** Two even steps read digits just as well.
- **Small flows bend clouds of points better than small stacks of layers.** With 32 at a time the
  layers catch up, and for circles and moons it is a draw.
- **Spirals depend on the start.** From some the flow foretells them well, from others not at all.

