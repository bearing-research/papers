## Use it

- **Your own tasks.** `learn` takes a list of tasks. Each holds pictures to learn from and to
  test on, as rows of pixels with a label from 0 to 9, and the order to read the pixels in.
- **Another guard.** `learn` has one place where a task ends and its springs are set. Replace
  `importance` there with your own measure of what matters.
- **Longer training, wider networks, more tasks.** Change `PASSES` and `SIZES` above `learn`,
  and `MANY` above `ten_tasks`. The table of the paper's sentences needs at least ten tasks.
- **Cite the paper** for the ideas: Kirkpatrick et al., *Overcoming catastrophic forgetting in
  neural networks*, PNAS 114 (13), 2017. Cite this notebook for the check.

*Data: MNIST, by LeCun, Cortes and Burges, from the copy PyTorch uses;
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), by Xiao, Rasul and
Vollgraf (2017, MIT license).*
