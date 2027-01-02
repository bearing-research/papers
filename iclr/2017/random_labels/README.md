# Understanding deep learning requires rethinking generalization, rebuilt

*Understanding deep learning requires rethinking generalization* (Zhang, Bengio, Hardt, Recht and
Vinyals, ICLR 2017, [arXiv:1611.03530](https://arxiv.org/abs/1611.03530)): give a network photos
with random labels, and it learns them all by heart. The paper's two plain networks and its kernel
method, written out in NumPy and SciPy, checked against its tables, and then tried with labels
that are partly wrong. The paper's convolutional networks and ImageNet are not tested here.

The first run downloads 155 MB. The rest takes about twenty minutes on four cores, and 10 GB of
memory.

## What came out

| | The paper | Here |
|---|---|---|
| One layer of 512, random labels, right in training | 99.3% | 99.0% |
| The same, right on new photos | 10.6% | 9.2% |
| Three layers of 512, random labels, right in training | 100% | 99.9% |
| The same, right on new photos | 10.5% | 10.4% |
| One layer, right labels, right on new photos | 50.5% | 51.0% |
| Three layers, right labels, right on new photos | 52.4% | 52.8% |
| Kernel that fits every label, new digits wrong | 1.2% | 1.22% |
| The same, new photos wrong | 46% | 43.2% |

- **The networks memorize**, and random labels take the small one 2.2 times as long as right ones. The
  paper has 2 times.
- **With right labels, regularization hardly matters.** It gains a kernel that learns from 8,000
  pictures nothing on digits and 0.7 points on photos. Weight decay gains the networks 0.1 points
  or less.
- **With 40% of the labels made random, it does.** The error of the same kernel on digits halves,
  from 10.7% to 5.4%, at the strength that does best on the new digits. The network is best after
  2 of its 47 passes, with 42% right, and ends at 32%.
  That networks learn simple patterns first and remember the rest later was shown by
  [Arpit et al. (2017)](https://arxiv.org/abs/1706.05394).

## What it shows

- **`# @fetch`.** The photos come pinned to a revision, and every file is recorded by address and
  digest.
- **A big table in little memory.** The kernel's 60,000 by 60,000 table takes 30 GB in the paper.
  Here half of it is kept, in tiles, and solved in place in 8 GB.
- **Caching.** 15 trained networks are one stored result. Change a figure and nothing trains
  again.

## Data

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), by Krizhevsky (2009), from
[its page on Hugging Face](https://huggingface.co/datasets/uoft-cs/cifar10), and MNIST, by LeCun,
Cortes and Burges, from the copy PyTorch uses.
