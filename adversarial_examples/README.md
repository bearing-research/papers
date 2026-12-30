# Explaining and Harnessing Adversarial Examples, rebuilt

*Explaining and Harnessing Adversarial Examples* (Goodfellow, Shlens and Szegedy, ICLR 2015,
[arXiv:1412.6572](https://arxiv.org/abs/1412.6572)): change every pixel of a picture a little, and a
network gives a wrong answer and is sure of it. The network, the attack and the training against it,
written out in NumPy, tested again on the paper's digits, and then tried with what came later.

The first run downloads 42 MB. The rest takes about an hour on four cores.

![Four digits a network reads rightly, and the same digits attacked, which it gets
wrong](results/1.png)

## What came out

Averages of five networks, on new digits. Where several ways to train are compared, of three.

| Network | Plain digits, wrong | Attacked in one step | Attacked in forty small steps *(not in the paper)* |
|---|---|---|---|
| Trained with dropout | 1.24% | 100% | 100% |
| **Trained on attacks too** | 1.15% | 12.8% | 99.7% |

- **The attack holds.** The paper has 89.4% wrong, here it is every digit, and the network is 94%
  sure of those answers. The same pictures fool softmax, which had no part in making them, every
  time. It gives the same wrong answer less often than in the paper, 58% of the time and not 85%.
- **The defence holds, and is thin.** Training on attacks lowers both errors, as in the paper. Small
  steps get past it, as [Madry and others](https://arxiv.org/abs/1706.06083) showed in 2017. On
  pictures of clothes it also costs accuracy: 11.3 to 13.6% wrong.
- **The reason holds in part.** The paper blames straight lines in many dimensions. Here the scores
  bend near the picture more than further out, and with a sixteenth of the pixels softmax is only a
  little harder to fool, and the maxout network easier.
- **The network that is unsure when fooled can be made sure.** Within the same distance of a digit,
  there are wrong answers that the paper's RBF network is 48% sure of on average.

Not tested: convolutional networks on photos, the paper's panda among them.

## What it shows

- **`# @fetch`** keeps the downloads, and `# @timeout` gives the long training its time.
- **Caching.** Every trained network is a stored result. Change an attack, a figure or a claim, and
  nothing trains again.

## Data

[MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) of Zalando Research.
