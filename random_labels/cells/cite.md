## Use it

- **Your own data.** `learn` takes pictures as rows of numbers with a label from 0 to 9, and
  `exact_fit` the same. Give your labels to `with_wrong` first, and see how well your model
  remembers nonsense.
- **Wrong labels.** `by_strength` shows how much regularization is worth on your data when some of
  the labels are wrong.
- **Another network.** Add its layers to `HIDDEN` and how far to train it to `UNTIL`.
- **Cite the paper** for the ideas: Zhang et al., *Understanding deep learning requires rethinking
  generalization*, ICLR 2017. Cite this notebook for the check.

*Data: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), by Krizhevsky (2009), from
[its page on Hugging Face](https://huggingface.co/datasets/uoft-cs/cifar10); MNIST, by LeCun,
Cortes and Burges, from the copy PyTorch uses.*
