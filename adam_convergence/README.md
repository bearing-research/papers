# On the Convergence of Adam and Beyond, rebuilt

*On the Convergence of Adam and Beyond* (Reddi, Kale and Kumar, ICLR 2018,
[arXiv:1904.09237](https://arxiv.org/abs/1904.09237)): a simple problem on which Adam walks to the
worst point, and AMSGrad, a fix of one line. The paper's two small problems over millions of steps,
its tests on digits and photos, and a look at whether the Adam that people use every day is safe.

The first run downloads 155 MB. The rest takes about 40 minutes on four cores.

![Average regret, and where each rule ends up](results/1.png)

## What came out

A number between -1 and 1 is to be learned. The best place is -1, and the worst is 1. The large
slope comes once in 101 steps in turn, or once in a hundred by chance.

| | Adam | AMSGrad | AdamNC |
|---|---|---|---|
| In turn: ends at | 1.000 | -1.000 | -1.000 |
| In turn: average regret | 0.200 | 0.008 | 0.022 |
| By chance: ends at, ten runs | 0.95 to 0.97 | -0.98 to -0.92 | -0.96 to -0.80 |

The training loss and the test loss, each rule at its best size of step and beta 2, averaged over
five starts on digits and four on photos:

| | Adam, training | AMSGrad, training | Adam, test | AMSGrad, test |
|---|---|---|---|---|
| Digits, logistic regression | 0.2409 | 0.2449 | 0.2708 | 0.2677 |
| Digits, a network | 0.0133 | 0.0090 | 0.0993 | 0.0866 |
| Photos, a smaller network | 0.271 | 0.273 | 1.94 | 1.80 |

- **Adam's wrong end is real**, and no size of step saves it. With the large slope in turn the best
  it does is 0.988.
- **Everyday Adam is not safe either.** People leave beta 2 at 0.999, which remembers about a
  thousand steps, and not at the paper's 0.99. With one large slope in 101 it still ends at 0.998,
  and with fewer at the same end. Its correction for the first steps changes nothing.
- **A longer memory mends it.** At 0.9999, ten thousand steps, it gets to the best point when one
  slope in 101 is large. For one in 1,001 that is far too short, since the memory needed grows with
  about the square of the wait. Zhang and others proved in 2022 that Adam gets there when beta 2 is
  large enough for the problem.
- **For real networks the gain is small.** AMSGrad learns a network for digits a little better on
  both counts. On logistic regression Adam fits what it learns from better, and AMSGrad does better
  on new digits.
- **On photos it only gets worse more slowly.** Both fit the photos equally well. Both get worse on
  new ones after about 1,500 steps, as they learn the photos by heart, and AMSGrad gets worse more
  slowly. Had they stopped at their best, there would be nothing between them.
- **It is just as fussy about its settings.** The training loss varies as much over all settings
  with one rule as with the other.

Not tested: the paper's own, wider network for photos, and its theorems, which are proofs.

## What it shows

- **Millions of steps in a second.** The walk is a loop in Numba, shared by every cell.
- **One function for three problems.** Logistic regression, the network for digits and the one for
  photos all learn with the same few lines.
- **Caching.** Change a claim and no walk or network runs again.

## Data

[MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) of Krizhevsky, Nair and Hinton.
