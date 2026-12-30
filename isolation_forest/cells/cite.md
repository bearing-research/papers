## Use it

- **Your own table.** `isolation(table, seed)` scores each row of an array of numbers, with none
  missing. For large tables use scikit-learn's `IsolationForest`, which gives almost the same
  scores.
- **Look at the top of the list, not at the area under the curve.** Check the first 50 rows by hand
  before you trust the rest.
- **Try histograms first.** They are simpler, they say which column was odd, and here they come
  close.
- **Do not take 256 rows a tree as settled.** On ForestCover, and on twice as many tables as not,
  more was better.
- **Leave out known anomalies, if you can.** On Annthyroid that is worth 0.10.
- **Cite the paper** for the idea: Liu, Ting and Zhou, *Isolation Forest*, ICDM 2008. Cite this
  notebook for the check.

*Data: [ADBench](https://github.com/Minqi824/ADBench) of Han and others, which took most tables from
the [ODDS library](https://odds.cs.stonybrook.edu/) and the UCI repository.*
