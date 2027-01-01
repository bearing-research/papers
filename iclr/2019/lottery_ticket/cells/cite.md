## Use it

- **Your own network.** `train(first, keep, pictures, steps, seed)` trains one from its first
  weights with only the weights in `keep`, and `after_a_round(keep, weights)` says which to keep
  next. Change `SIZES` for other layers.
- **To make a small network, prune in rounds.** Pruning once is far cheaper, and nearly as good down
  to a fifth of the weights. Below that, rounds win.
- **Keep the first weights.** Save them before training. If you kept only their signs, most of the
  gain is still there.
- **It saves no time by itself.** To find a ticket, the whole network has to be trained first, again
  and again. And most hardware is no faster with weights missing here and there.
- **Cite the paper** for the idea: Frankle and Carbin, *The Lottery Ticket Hypothesis: Finding
  Sparse, Trainable Neural Networks*, ICLR 2019. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) of Zalando Research.*
