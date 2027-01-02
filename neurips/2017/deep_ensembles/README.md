# Deep Ensembles, rebuilt

*Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles* (Lakshminarayanan,
Pritzel and Blundell, NeurIPS 2017, [arXiv:1612.01474](https://arxiv.org/abs/1612.01474)): how can a
neural network tell us that it does not know? Teach the same network five times, each from its own
random start, and see where the five disagree. Here it is in JAX, on eight tables and on pictures,
next to the rival of its day and to one large network.

The first run downloads 60 MB. The rest takes about 40 minutes on four cores.

![Mistakes, surprise, and how unsure they are of letters, with 1, 5 and 10 networks](results/2.png)

## What came out

*Surprise* is minus the log likelihood of what is new. Low is good.

| | One network | Five | Ten | Dropout, ten passes |
|---|---|---|---|---|
| Digits, wrong | 1.94% | 1.33% | 1.36% | 1.80% |
| Digits, surprise | 0.071 | 0.043 | 0.040 | 0.058 |
| Shown letters too, right when it says it is sure | 61% | 77% | 79% | 72% |
| Clothes, wrong | 10.9% | 9.4% | 9.1% | 11.1% |

- **More networks help,** on every measure for digits, and *(not in the paper)* for clothes. Most of
  the gain is there with five.
- **On tables they beat dropout** on seven of eight. On the smallest, with 308 yachts, dropout is
  clearly better, where the paper had it behind.
- **Learning how unsure to be** helps on five of the eight tables, and hurts on the two smallest.
- **Among strangers it is closer than the paper says.** Dropout that leaves out half of the numbers
  is less sure about letters than ten networks are, and right more often when it is sure, 84 against
  79%. But it makes about twice as many mistakes on digits.
- **It is not the number of weights** *(not in the paper)*. One network as large as the five
  together is no better than a small one on digits, and barely better on clothes.

Not tested: street numbers and ImageNet, which need far more computing.

## What it shows

- **`# @fetch`** keeps the 17 downloads, and `# @timeout` gives the long cells their time.
- **Caching.** The settings, the tables, the digits and the clothes are results of their own. Change
  a claim or a figure, and nothing is learned again.

## Data

Tables of the [UCI Machine Learning Repository](https://archive.ics.uci.edu), from the [code for the
paper on dropout](https://github.com/yaringal/DropoutUncertaintyExps) by Gal and Ghahramani.
[MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges,
[EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) of Cohen and others, and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) of Zalando Research.
