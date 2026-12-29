# Overcoming catastrophic forgetting in neural networks, rebuilt

*Overcoming catastrophic forgetting in neural networks* (Kirkpatrick, Pascanu, Rabinowitz and
others, PNAS 2017, [arXiv:1612.00796](https://arxiv.org/abs/1612.00796)): can a network learn a
new task without losing the old ones? The paper's method, elastic weight consolidation (EWC),
written out in NumPy, checked against its Figure 3, and then tried where the paper did not. The
paper's ten Atari games are not tested here.

The first run downloads 42 MB. The rest takes about ten minutes on four cores.

## What came out

Test pictures right, averaged over the tasks learned so far:

| | The paper | Here |
|---|---|---|
| Two tasks, EWC | 98.3% | 96.1% |
| Ten tasks, EWC | 96.9% | 95.2% |
| Ten tasks, dropout | 78.3% | 72.5% |
| Ten tasks, trained plainly | | 78.1% |
| Ten tasks, 487 old pictures of each kept instead | | 95.4% |
| Ten tasks on clothes, EWC | | 67.2% |
| Ten tasks on clothes, 487 old pictures of each kept | | 80.8% |

- **It works on the paper's test**, with a 25th of the paper's training.
- **Old pictures do as well in the same memory.** EWC keeps two numbers for each weight, 3.8 MB
  in all. That is also the size of 487 pictures of each task. That a small store of examples
  does well is known ([Chaudhry et al., 2019](https://arxiv.org/abs/1902.10486)).
- **It does not carry over to every test.** With digits learned two at a time it ends at 32%
  right at best, where no springs at all give 20% and 100 stored pictures of each task give 85%.
  [Van de Ven and Tolias (2019)](https://arxiv.org/abs/1904.07734) showed this first.

## What it shows

- **`# @fetch`.** Eight files, the clothes pinned to a revision, each recorded by address and
  digest.
- **A training loop in the open.** A network, its gradients and the paper's springs in two short
  cells, with nothing but NumPy.
- **Caching.** 11 networks each learn ten tasks in one stored result. Change a figure and
  nothing trains again.

## Data

MNIST, by LeCun, Cortes and Burges, from the copy PyTorch uses, and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), by Xiao, Rasul and Vollgraf
(2017, MIT license).
