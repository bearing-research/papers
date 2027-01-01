# The Lottery Ticket Hypothesis, rebuilt

*The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks* (Frankle and Carbin, ICLR
2019, [arXiv:1803.03635](https://arxiv.org/abs/1803.03635)): inside a network are much smaller ones
that learn as well as the whole, if each of their weights starts from the value it had there. The
network and the pruning, written out in NumPy, tested again on the paper's digits, and then taken
apart to see what makes a small network win.

The first run downloads 42 MB. The rest takes about 55 minutes on four cores.

## What came out

Averages of five networks. *Best step* is when training would stop early, *right* is on new digits
at that step. The whole network's are 4,400 and 97.90%.

| Weights left | 21.1% | | 13.5% | | 3.6% | |
|---|---|---|---|---|---|---|
| | best step | right | best step | right | best step | right |
| **Winning ticket** | 2,480 | 98.35% | 3,240 | 98.34% | 4,600 | 98.03% |
| New first weights | 7,200 | 97.95% | 7,960 | 97.77% | 13,560 | 97.04% |
| Random places | 6,960 | 97.60% | 10,160 | 97.48% | 21,760 | 95.92% |
| Pruned once | 3,680 | 98.19% | 4,880 | 98.11% | 14,760 | 97.32% |
| Only the signs *(not in the paper)* | 4,040 | 98.18% | 4,000 | 98.17% | 6,680 | 97.85% |
| As many for each pixel *(not in the paper)* | 6,960 | 97.67% | 10,320 | 97.58% | 23,520 | 95.97% |

- **It holds.** At 21% the ticket is at its best 44% sooner than the whole network. The paper has
  38%. At 13.5% it is 0.45 points better, where the paper has more than 0.3.
- **The start matters, and mostly its signs.** With new first weights the same network is slower and
  worse. With new sizes but the old signs it gets most of the way back, as
  [Zhou and others](https://arxiv.org/abs/1905.01067) found in 2019.
- **A ticket is more than a choice of pixels.** With as many weights for each pixel, led to random
  neurons, a network does hardly better than with weights at random places.
- **It holds on clothes too.** On Fashion-MNIST a ticket with 13.5% of the weights is at its best
  38% sooner, and 0.7 points better.

Not tested: the paper's larger networks, on photos.

## What it shows

- **`# @loop`** runs the rounds of pruning, one after the other. Each round is stored, so the
  network after any of them can be looked at.
- **`# @fetch`** keeps the downloads, and `# @timeout` gives the long tests their time.
- **Caching.** The tests are stored results. Change a figure or a claim and nothing trains again.

## Data

[MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) of Zalando Research.
