# Generative Adversarial Nets, rebuilt

*Generative Adversarial Nets* (Goodfellow, Pouget-Abadie, Mirza, Xu, Warde-Farley, Ozair, Courville
and Bengio, NeurIPS 2014, [arXiv:1406.2661](https://arxiv.org/abs/1406.2661)): teach a network to
make things that look real by letting it play against a second one that tries to tell real from
made. Here is the game in JAX, first where the truth can be counted, and then for handwritten digits
with the settings that the authors published.

The first run downloads 12 MB. The rest takes about 40 minutes on four cores.

![Made digits after 4,000, 10,000 and 40,000 rounds, and the nearest real ones](results/2.png)

## What came out

| | The paper | Here |
|---|---|---|
| Made points, times as far from real ones as real ones are, 1,000 at a time | | 1.0 to 1.9 |
| The same with 5,000 at a time | | 1.1 to 4.1 |
| Digits, score (log likelihood under small round hills) | 225 | 164 |
| Slopes early on, raising log D against lowering log(1 − D) | "much stronger" | 7 times |
| Distance to the nearest digit it learned from, times that of new ones | | 1.09 to 2.06 |

- **The game works for points,** until many are compared at a time.
- **The judge is not near its best on the way,** which the paper's proof needs. On a line the best
  one can be counted, and the correlation with it stays below 0.5 in the second half.
- **The digits score lower than the paper's.** Played three times as long outside the notebook they
  get 187, and are still rising slowly.
- **One of three games falls apart.** With the authors' settings, one start ends up making the same
  few dots whatever the noise.
- **In the games that work it makes all ten digits** *(not in the paper)*, though too many ones.
- **The score is a poor one** *(not in the paper)*: a list of 1,000 averages of digits gets 284, and
  real digits 246. [Theis and others](https://arxiv.org/abs/1511.01844) showed this in 2016.

Not tested: faces, which are not public, and small photos, for which the paper gives no number.

## What it shows

- **`# @fetch`** keeps the downloads, and `# @timeout` gives the long cells their time.
- **Caching.** The five games for digits are one stored result. Change a figure, a score or a claim,
  and nothing is played again.

## Data

[MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges.
