## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **One network.** The paper's plain network with two layers of 200, on digits. Its convolutional
  network, its photos and its two networks for text are left out.
- **Fewer step sizes.** About three for each setting, each 2.15 times the one before. The paper
  tried 11 to 13 finer ones. So the best number of rounds here may be a little too high.
- **One start for each setting**, as in the paper. A few rounds more or less mean nothing.

A cell that says *not tested* is one where there was nothing simple to add.
