# Isolation Forest, rebuilt

*Isolation Forest* (Liu, Ting and Zhou, ICDM 2008,
[doi:10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17)): cut a table at random until every
row is alone, and the rows that are alone soonest are the odd ones. The forest, written out in
NumPy, tested again on ten of the paper's twelve tables, and then on 29 others.

The first run downloads 15 MB. The rest takes about ten minutes on four cores.

## What came out

The area under the curve: the chance that an anomaly scores higher than an ordinary row.

| Table | Rows | Paper | Here | Distance to neighbors, here | Anomalies in the first 100 rows listed *(not in the paper)* |
|---|---|---|---|---|---|
| Http | 567,498 | 1.00 | 1.00 | 0.23 | 54 |
| ForestCover | 286,048 | 0.88 | 0.88 | 0.78 | 6 |
| Smtp | 95,156 | 0.88 | 0.91 | 0.88 | 0 |
| Shuttle | 49,097 | 1.00 | 1.00 | 0.63 | 99 |
| Mammography | 11,183 | 0.86 | 0.86 | 0.83 | 39 |
| Annthyroid | 7,200 | 0.82 | 0.82 | 0.82 | 60 |
| Satellite | 6,435 | 0.71 | 0.70 | 0.66 | 94 |

- **It holds, and is fast.** Half a million rows take a few seconds on one core.
- **On other tables it is one good method among several.** On 29 that the paper did not use it is
  ahead of distance on 16. Adding up how rare a row is in each column alone is only 0.01 behind it
  on average.
- **Small samples are for speed.** The paper says they also find more, since anomalies hide each
  other in a crowd. On 32 real tables, 256 rows a tree are better on 5 and all rows on 11.
- **Its way with useless columns breaks on long tails.** 506 columns of flat noise do little harm.
  Lognormal noise, which looks like amounts of money, brings Mammography from 0.86 to 0.51.
- **A high score is not a useful list.** See the last column.

## What it shows

- **`# @fetch`** keeps 39 tables, each at a fixed version.
- **Caching.** Add a method to the comparison, and the timings and the sweeps are not run again.

## Data

[ADBench](https://github.com/Minqi824/ADBench) of Han and others, which took most tables from the
[ODDS library](https://odds.cs.stonybrook.edu/) and the UCI repository.
