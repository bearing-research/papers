## Use it

- **Use it where networks are deep or rates are high.** In a small network whose rate has been
  chosen with care, it buys little.
- **It forgives a poor choice of rate and of first weights.** That is worth a lot when there is no
  time to try them all.
- **Mind the switch.** A normalized network works one way while it learns and another when it is
  used. Forgetting to switch is the most common mistake with it.
- **Do not explain it by steady inputs.** See Santurkar and others, *How Does Batch Normalization
  Help Optimization?*, NeurIPS 2018.
- **Cite the paper** for the method: Ioffe and Szegedy, *Batch Normalization: Accelerating Deep
  Network Training by Reducing Internal Covariate Shift*, ICML 2015. Cite this notebook for the
  check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) of Krizhevsky, Nair and Hinton.*
