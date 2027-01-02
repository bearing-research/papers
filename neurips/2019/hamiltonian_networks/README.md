# Hamiltonian Neural Networks, rebuilt

*Hamiltonian Neural Networks* (Greydanus, Dzamba and Yosinski, NeurIPS 2019,
[arXiv:1906.01563](https://arxiv.org/abs/1906.01563)): do not learn how a system moves, learn its
energy, and read the movement off that. Both ways in JAX, for a spring, a pendulum, two bodies in
orbit, and a pendulum seen in pictures only.

The first run downloads nothing but its packages. It takes about 20 minutes on four cores.

![Runs of the spring and the pendulum, and how far their energy strays](results/1.png)

## What came out

How far the energy is off over a long run, as the average of the squares:

| | Direct network | Hamiltonian network | The paper: direct | The paper: Hamiltonian |
|---|---|---|---|---|
| Spring | 0.039 | 0.00014 | 0.170 | 0.00038 |
| Pendulum | 0.092 | 0.0012 | 0.042 | 0.025 |
| Two bodies | 0.46 | 0.00010 | 0.063 | 0.00004 |
| Pendulum in pictures | 0.010 | 0.00036 | 0.0093 | 0.00015 |

- **The energy: kept.** In all four systems, and by more than the paper's own numbers for the
  pendulum.
- **The place: no better.** After 20 units of time both networks are equally far from the true state
  for the spring, and the Hamiltonian one is a little farther for the pendulum. It goes round the
  right circle, at the wrong pace. The noise on what it learned from makes its slopes too small, and
  the authors' remedy, to let it run 9% longer, is too much here. Given the
  best of five paces each, it is nearer for the pendulum (0.65 against 1.53) and farther for the
  spring (0.15 against 0.07).
- **The noise makes most of the drift.** Learning from clean runs, the direct network keeps the
  spring's energy as well as the other one, and stays closer to the true state. For the pendulum the
  Hamiltonian network still keeps the energy 70 times better.
- **What it learns is the energy.** Its one number goes together with the true energy almost
  perfectly, 0.998 and above for the spring and the pendulum. For two bodies it is 0.9896 from one
  start of three, just under the mark of 0.99.
- **With two bodies its losses are 4 times lower**, not 10 times as in the paper.
- **Telling less helps less.** A network told only that places move with the momentum strays less
  than the direct one, and still 26 times or more as far as the Hamiltonian one.
- **With friction it fails**, as the authors say it must: its energy is off by 9, the direct
  network's by 0.01.
- **Backwards: so can any smooth network.** Both come back to the start to eight digits. What only
  the Hamiltonian one does is to keep the size of a patch of starts: it stays 1.000, while the
  direct one's shrinks to 0.45 or grows to 3.6.

Not tested: the paper's real pendulum, whose data could not be reached from here, and its first
results with three bodies.

## What it shows

- **Many starts at once.** Each network learns from several starts in one go, so every number is an
  average.
- **Single precision to learn, double to follow.** The long runs are worked out in double precision
  in the same notebook.
- **Caching.** Change a figure or a claim and nothing learns again.

## Data

All drawn by the notebook.
