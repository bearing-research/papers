## Use it

- **Your own data.** `Quick(Fourier, count, width, hold).fit(x, y).predict(new_x)` takes numbers in
  columns. `best_setting` shows how to choose the width and the hold. Put columns on the same scale
  first.
- **Which kind?** Try grids where near neighbours tell most, and waves where the answer changes
  smoothly.
- **Ready made.** scikit-learn has the waves as `RBFSampler`, and columns made from known rows as
  `Nystroem`.
- **Cite the paper** for the idea: Rahimi and Recht, *Random Features for Large-Scale Kernel
  Machines*, NeurIPS 2007. Cite this notebook for the check.

*Data: the computer activity table of [Delve](https://www.cs.toronto.edu/~delve/data/datasets.html),
1990 census house prices from the same place, [Adult](https://doi.org/10.24432/C5XW20) of Becker and
Kohavi, and [Covertype](https://doi.org/10.24432/C50K5N) of Blackard (both CC BY 4.0), from copies
on Hugging Face.*
