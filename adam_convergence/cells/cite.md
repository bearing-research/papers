## Use it

- **Adam is still a good first choice.** What breaks it is a slope that is large and rare, so rare
  that Adam has forgotten the last one.
- **If yours are like that, use AMSGrad.** A longer memory also mends it, but it must grow with
  about the square of the wait between large slopes: for one in 1,001 it takes hundreds of thousands
  of steps. In PyTorch that is `torch.optim.Adam(..., amsgrad=True)`.
- **Choose the size of step for each.** With the same size, AMSGrad takes smaller steps, and looks
  better or worse for that reason alone.
- **Cite the paper** for the idea: Reddi, Kale and Kumar, *On the Convergence of Adam and Beyond*,
  ICLR 2018. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) of Krizhevsky, Nair and Hinton.*
