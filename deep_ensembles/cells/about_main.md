## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. No mark was changed.
What differs from the paper, and what was settled later:

- **Eight tables of the paper's ten.** Boston housing is left out, because one of its columns is
  made from race. The year of a song is left out for its size.
- **How fast each way learns** is chosen here on rows held back. The paper gives 0.1 for all, and in
  a trial that made networks taught by the log score fly apart. The dropout network also chooses how
  much to drop and how much noise to expect, as in its own paper.
- **The strangers** are handwritten letters, not letters in many fonts, which could not be had from
  a place that this notebook can reach.
- **Clearly better** means, for the tables, by more than two standard errors over the splits. For
  the pictures, every group of networks on one side must be better than every group on the other.
- **After the code review** two things changed. Dropout is judged with averages and spreads that
  were taken with numbers left out, and the spread of a mix is added up in a way that cannot round
  to zero. No verdict changed.
- **Street numbers and ImageNet** need far more computing than this.

A cell that says *not tested* is one that this notebook cannot answer.
