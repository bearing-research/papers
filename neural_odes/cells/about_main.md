## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **The networks for digits are smaller**, with half as many filters, and learn for 2,500 steps, in
  which the solver is allowed errors ten times as large as the paper's.
- **This is the second run.** In the first, all three networks for digits learned with the same
  small steps, which held back the two that share one block. Now each kind has the size that did
  best on digits held back from those to learn from. The flow for circles and moons now learns as
  long as the paper's, and has to win by 0.01. A flow that is nearer in most
  of the nine cases, but not in eight, now counts as in part. No other mark was made easier.
- **Spirals are judged twice.** A quarter of the points to foretell lie farther out than any that
  the networks learned from, and these decide the average over all. So the error is also given for
  the others, and the flow has to win on both.
- **The way back.** The first versions of the paper say that it takes half as many looks as the way
  there. The latest one says about 0.8, since others found a mistake in how the looks were counted
  ([the corrected paper](https://arxiv.org/abs/1806.07366), section 3). The claim tested is the
  corrected one.
- **Two of the three shapes end.** In the paper they go on for ever. Here they are made to fade out
  beyond 4 to either side, so that there is a true answer to measure against.
- **The planar layers learn with Adam** and for 50,000 steps, not 500,000. Both ways try two rates,
  and the better one counts.

A cell that says *not tested* is one where there was nothing simple to add.
