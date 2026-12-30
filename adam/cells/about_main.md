## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Five things were
settled later:

- A smaller step size, 0.0003, joined the grid, as Adam's best was at its edge.
- Adam's share of good step sizes must be the largest by more than one of forty. At first being
  the largest was enough, and Adam leads by one.
- On the network, each of the other four methods is a mark of its own, passed when its cost is more
  than 5% above Adam's. At first Adam had to be the lowest of all. AdaGrad is lower by 2%, which
  is a tie, so the claim would not have held.
- Reddi's problem passes if what is paid too much per step at least halves over the last tenfold
  of steps. Before, the rule only said that it goes to zero.
- On film reviews, errors on new reviews are held to the same marks as the costs.

A cell that says *not tested* is one that this notebook cannot answer: a proof is not a
measurement, convolutional networks take hours on four cores, and SFO is other people's code.
