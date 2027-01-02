## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **Small heads.** The scans are of heads 64 points a side, not 512. With 20 sides and 64 lines, the
  sums say more about a small head than they do about a big one.
- **Other pictures.** Six photos of the Kodak set in place of 16 from DIV2K, and text and heads
  drawn by the notebook from the paper's description.
- **Learning in batches.** Each of the 2,000 steps on photos and text looks at 1,024 of the 65,536
  points shown, where the paper looks at all. Next to a picture program the best way is run again
  with 4,096.
- **Step sizes without many waves** are chosen on pictures held back, like the spreads. With the
  authors' step of 0.01 the plain network fell to all black on the small heads.
- **No solid shapes, resonance scans or views of a scene**, which take a graphics card.

A cell that says *not tested* is one where there was nothing simple to add.
