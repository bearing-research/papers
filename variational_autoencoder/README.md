# Auto-Encoding Variational Bayes, rebuilt

*Auto-Encoding Variational Bayes* (Kingma and Welling, ICLR 2014,
[arXiv:1312.6114](https://arxiv.org/abs/1312.6114)): teach one network to guess the few hidden
numbers behind a picture, and another to draw the picture from them, both at once. This is the
variational autoencoder. Here it is in JAX, next to the two older ways the paper compares it with,
all learning from the same digits.

The first run downloads 42 MB. The rest takes about an hour on four cores, and up to 5 GB of
memory.

![The bound while learning, for five sizes and two ways to learn](results/1.png)

## What came out

All numbers are nats per new digit, after 10 million digits seen. Higher is better.

| Hidden numbers | The paper's way | Wake and sleep |
|---|---|---|
| 3 | -142.6 | -151.9 |
| 5 | -124.7 | -133.2 |
| 10 | -107.6 | -115.4 |
| 20 | -101.5 | -116.0 |
| 200 | -105.8 | -146.8 |

- **It beats wake and sleep** with every number of hidden numbers, on digits and on clothes.
- **Spare hidden numbers do not make it learn by heart.** Given 200, it uses 61. But they are not
  free: new digits do better with 20.
- **Few digits are another matter** *(not in the paper)*. With 1,000 to learn from, it does learn
  them by heart, with 20 hidden numbers and, later, with 200.
- **One random draw is nearly as good as ten,** less than a nat behind, and its slope is far calmer
  than the older one, which has at least 12,000 times the variance.
- **Monte Carlo EM is catching up.** With 50,000 digits it starts 21 nats behind and ends 3 behind.

Not tested: the paper's pictures of a face.

## What it shows

- **Four models at once.** `notebook.toml` asks JAX for four devices, and a cell gives each its own
  model. That is more than twice as fast as one after another.
- **Caching.** Each set of trained models is a stored result. Change a figure or a claim, and
  nothing is learned again.

## Data

[MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) of Zalando Research (MIT).
