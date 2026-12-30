## Use it

- **Your own data.** Both methods take pictures as rows of numbers, with a label from 0 to 9. For
  `learn`, put the rows through `whitened` first. For `exact_fit`, divide them by 255 as 32-bit
  numbers, as `ready` does. Give the labels to `with_wrong`, and see how well your model remembers
  nonsense.
- **Wrong labels.** `by_strength` takes the same pictures as `exact_fit`, and shows how much
  regularization is worth on them when some of the labels are wrong.
- **Another network.** Add its layers to `HIDDEN` and how far to train it to `UNTIL`.
- **Cite the paper** for the ideas: Zhang et al., *Understanding deep learning requires rethinking
  generalization*, ICLR 2017. Cite this notebook for the check.

*Data: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), by Krizhevsky (2009), from
[its page on Hugging Face](https://huggingface.co/datasets/uoft-cs/cifar10); MNIST, by LeCun,
Cortes and Burges, from the copy PyTorch uses.*
