## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Five things were
settled later. None of them makes a verdict better for the paper:

- A smaller step size, 0.0003, joined the grid, as Adam's best was at its edge.
- Adam's share of good step sizes must be the largest by more than one of forty. At first being
  the largest was enough, and Adam leads by one.
- On new digits, each of the other four methods must get at least 0.1 points more wrong than Adam.
  At first Adam only had to come within 0.1 points of the best, which most of them do.
- On film reviews, errors on new reviews are held to the same marks as the costs.
- The network trains for 50 passes. At first it was 15, where Adam and AdaGrad tied. That was not
  fair to the paper, as after 15 its own figure does not have Adam ahead either.

On the network each method ran once at each step size, so AdaGrad's lead of 13% may be luck. But
Adam's cost had to be the lowest, and it is not. Sizes dropped after three passes could have caught
up later, so for each method the next smaller one than its best was trained for all 50 passes too,
outside this notebook. All ended higher: Adam at 0.0001 has 0.0110.

A cell that says *not tested* is one that this notebook cannot answer: convolutional networks take
hours on four cores, and SFO is other people's code. The proof that Adam always gets there is not
in the table, as a proof is not something to measure. The problem above is the answer to it.
