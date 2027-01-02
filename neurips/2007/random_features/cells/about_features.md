## Trade the kernel for random columns

A kernel machine judges a new row by how close it is to every row it learned from. Closeness is a
function of two rows, the kernel, and with it a simple straight-line method can follow any curve.
But a million rows make a million million pairs. Learning needs them all, and every answer goes back
over all million rows.

The paper turns this round. Give each row a few hundred new columns, made at random, so that the
plain inner product of two rows is on average exactly their kernel. Then learn a straight line on
those columns, with the fast tools there are for that.

- **Waves.** Each column is $\sqrt{2/D}\,\cos(\omega \cdot x + b)$, with a random direction $\omega$
  and shift $b$. For normally distributed directions this gives the Gaussian kernel,
  $e^{-\gamma \lVert x-y \rVert^2}$.
- **Grids.** Lay a grid of random width and shift over the space, and give each cell a column that
  says "this row is in here". Two close rows often share a cell. With widths drawn from a gamma
  distribution this gives the Laplace kernel, $e^{-\gamma \lVert x-y \rVert_1}$.
