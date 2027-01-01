## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Three things were
settled later. None of them makes a verdict better for the paper:

- A tenth of the plain network's best rate was added when the first results were in, as the curves
  in the paper's figure 1 look like a slow rate. Of the verdicts only one uses it, whether steady
  inputs are why it is faster, since at the best rate it is not.
- The paper's network for photos has 13.6 million weights and learned from 1.2 million photos. Ours
  has eight layers and 50,000 small photos, so its results are listed beyond the paper's setup.
- Dropout is tried at 10, 20 and 50%, and the best on digits held back is the one that counts.

A cell that says *not tested* is one where there was nothing simple to add. Six networks together,
with the record on ImageNet, are out of reach here.
