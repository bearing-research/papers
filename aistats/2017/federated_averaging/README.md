# Federated Averaging, rebuilt

*Communication-Efficient Learning of Deep Networks from Decentralized Data* (McMahan, Moore, Ramage,
Hampson and Agüera y Arcas, AISTATS 2017, [arXiv:1602.05629](https://arxiv.org/abs/1602.05629)): the
paper that named federated learning. Data stay on the phones, each phone teaches its own copy of the
network, and a server averages the copies. The paper's hundred clients and its plain network on
handwritten digits, written out in numba.

The first run downloads 11 MB and its packages. It takes about an hour on four cores.

![Two networks and their average, with the same start and with their own](results/1.png)

## What came out

Rounds until 97 of 100 test digits are read right, with 10 of the 100 clients taking part in a
round. *Mixed*: each client has all kinds of digits. *Split*: most have only two kinds.

| Each client, each round | Mixed | Paper | Split | Paper |
|---|---|---|---|---|
| One step on all its 600 digits | 518 | 1,468 | 539 | 1,817 |
| 10 passes, all at once | 71 | 156 | 440 | 1,100 |
| 1 pass, batches of 50 | 51 | 144 | 330 | 1,183 |
| 1 pass, batches of 10 | 36 | 92 | 175 | 831 |
| 10 passes, batches of 50 | 21 | 45 | 202 | 881 |
| **10 passes, batches of 10** | **18** | 34 | **130** | 497 |

- **Work between rounds saves rounds**, as the paper says: 29 times fewer at best when the digits
  are mixed (the paper has 43), and 4 times fewer when they are split (3.7).
- **All numbers are two to five times lower than the paper's**, the plain way's too. Where the
  networks start from is the likeliest reason, since the paper does not say how it drew them.
- **The average of two networks** taught on different digits is better than either, if they began
  from the same start (loss 0.40, and 0.44 to 0.48). Begun apart, it is far worse (1.08 to 1.21).
- **More clients a round** help when batches are small: ten in place of one need 3.8 times fewer
  rounds (mixed) and 6 times fewer (split). With one step on all digits they save nothing. Fifty are
  little better than ten.
- **It also ends higher:** at best 98.5 of 100 digits are read right, next to 98.0 for one step a
  round after ten times the rounds.
- **A simpler help closes much of the gap.** If the server keeps going a little in the direction of
  the rounds before, one step a round takes 151 rounds (mixed) and 208 (split), in place of 518 and
  539. [Hsu and others, 2019](https://arxiv.org/abs/1909.06335) give averaging the same push.
  Without it, averaging still needs 8 times fewer when the digits are mixed, but only 1.6 times
  fewer when they are split.

## What it shows

- **Clients side by side.** Each client's learning is a loop in numba, and the clients of a round
  run on all cores.
- **Step sizes searched, not guessed.** From a first size the search goes up and down as long as the
  rounds get fewer.
- **Caching.** Figures and claims can change without starting the clients again.

## Data

Handwritten digits (MNIST).
