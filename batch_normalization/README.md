# Batch Normalization, rebuilt

*Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*
(Ioffe and Szegedy, ICML 2015, [arXiv:1502.03167](https://arxiv.org/abs/1502.03167)): level what
each neuron is given, over the few examples at hand, and deep networks learn many times faster. The
method in a few lines of JAX, the paper's test on digits, its larger claims on small photos, and a
test of why it works.

The first run downloads 155 MB. The rest takes about an hour on four cores.

![Photos read right as each network learns, with ReLU and with sigmoids](results/3.png)

## What came out

Digits, with the paper's network of three layers of 100 sigmoids. Every choice is the best one for
the plain network.

| | Plain | Normalized | Normalized, then disturbed |
|---|---|---|---|
| Steps to 95% right | 2,400 | 2,440 | 2,480 |
| Right after 50,000 steps | 97.2% | 97.6% | 97.7% |
| How far the middle of a neuron's inputs moves | 2.2 | 1.2 | 2.8 |
| Steps to 95%, at a tenth of the rate | 12,120 | 6,880 | 7,320 |
| How far the middle moves, at a tenth | 0.9 | 0.4 | 1.9 |
| Right at 5 and 30 times the rate | 97.3%, 9.7% | 97.4%, 96.6% | |

Small photos, with eight layers:

| | Plain | Normalized |
|---|---|---|
| Right after 20,000 steps, ReLU | 70.0% | 76.1% |
| Steps to the plain network's best | 18,500 | 5,500 |
| Right after 20,000 steps, sigmoids | 10.0% | 68.5% |

- **With well-chosen rates it is hardly faster on digits**, though it ends up better. At the plain
  network's best rate both need 2,400 steps, and at its own best rate the normalized one needs
  1,920. At a tenth of the rate it is nearly twice as fast, and the curves look like the paper's.
  The paper does not say which rate it used.
- **It forgives a poor choice** of rate and of first weights. That may be its largest gift.
- **Higher rates did not make it faster on photos.** At the plain network's best rate it needs 5,500
  steps to catch up with it, and at five times that rate 6,000. The paper has 14 times fewer steps,
  with a far larger network on ImageNet. Here it is three times fewer.
- **Steady inputs are not why it works.** With noise put back in after the normalization, and a
  tenth of the rate, the inputs wander twice as far as in the plain network, and it is still far
  faster. At the best rate, where it was no faster, it is no slower either. Santurkar and others
  showed this in 2018.
- **It does not replace dropout here.** With 5,000 digits to learn from, it gets 92.8% right alone
  and 94.0% with dropout. The plain network with dropout gets 93.5%.

Not tested: ImageNet, and so the six networks that set a record there.

## What it shows

- **One function for every network.** Digits and photos, plain and normalized, with dropout or noise
  or neither, are all run by the same short cell.
- **`# @timeout`** gives the long tests their time, and **`# @fetch`** keeps the downloads.
- **Caching.** The 134 networks are stored results. Change a figure or a claim and nothing runs
  again.

## Data

[MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) of Krizhevsky, Nair and Hinton.
