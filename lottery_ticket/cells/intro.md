# The Lottery Ticket Hypothesis, rebuilt

Jonathan Frankle and Michael Carbin, ICLR 2019 ([paper](https://arxiv.org/abs/1803.03635)).

Nine tenths of a trained network's weights can be removed, and it still works. So why not train the
small network from the start? That was known to go badly. *The Lottery Ticket Hypothesis: Finding
Sparse, Trainable Neural Networks* says that it goes well if every weight that is left starts from
the value it had in the large network. A large network is then like a stack of lottery tickets: some
small network in it happened to draw a good start. The paper calls that one a *winning ticket*.

This notebook writes the network and the pruning in a few lines each, repeats the paper's test on
handwritten digits, and then asks what makes a ticket win: its places, the size of its first
weights, or only their signs.

**What came out**

- It holds. With 21% of its weights the network is at its best after 2,480 steps in place of 4,400,
  44% sooner, where the paper has 38%. With 13.5% it gets 98.34% of new digits right, and the whole
  network 97.90%. With 3.6% it is about where the whole network is.
- The start matters. Give the same small network new random weights, and at 21% it takes 2.9 times
  as long and is 0.4 points worse.
- Most of that is in the signs. Keep only whether each weight starts above or below 0, draw its size
  anew, and at 13.5% it gets 98.17% right, between the ticket's 98.34% and the 97.77% with new
  weights. At 3.6% it is 97.85%, between 98.03 and 97.04%.
- A ticket is not just a list of the pixels worth looking at. Leave each pixel as many weights as it
  has in the ticket, but lead them to random neurons, and the network does hardly better than with
  weights at random places.
- Pruning once, not round by round, also gives a winning ticket at 21%: 98.19% right, after 3,680
  steps. At 13.5% it is still better than the whole network, but no longer sooner. At 3.6% it is
  behind on both.
- On pictures of clothes, which the paper did not try, it holds too: sooner, and 0.7 points better
  with 13.5% of the weights.

This is the smallest of the paper's networks, on easy pictures. Its larger ones, on photos, were not
tested here. For networks larger still,
[Frankle and others (2020)](https://arxiv.org/abs/1912.05671) found that the weights have to go back
to an early moment of training, not to the very start. That the signs count most was found by
[Zhou and others (2019)](https://arxiv.org/abs/1905.01067).

Press **Run All**. The first run downloads 42 MB. The rest takes about 55 minutes on four cores.
