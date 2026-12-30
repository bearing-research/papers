# Isolation Forest, rebuilt

Fei Tony Liu, Kai Ming Ting and Zhi-Hua Zhou, ICDM 2008
([paper](https://doi.org/10.1109/ICDM.2008.17)).

How do you find the odd rows in a table when nobody has marked any? Most methods learn what is
ordinary and look for what is far from it. *Isolation Forest* turns that round. Cut the table at
random, again and again, until every row is alone. A row that is alone after few cuts is odd. It is
in most libraries today, and often the first thing tried.

This notebook writes the forest in a few lines, runs the paper's tests on ten of its twelve tables,
and then asks what the paper did not: does it hold on 29 other tables, and can you use what it
finds?

**What came out**

- The paper's numbers come back almost to the digit. On Http the area under the curve is 1.00, on
  ForestCover 0.88, on Shuttle 1.00, as in the paper.
- It is ahead of a search for near neighbors on all seven tables of over 1,000 rows, if only just on
  one. On 29 other tables it is ahead on 16, so there the choice is close to even.
- Adding up how rare a row is in each column, with no trees at all, is only 0.01 behind it on
  average on those 29.
- Small samples are fast, and mostly not better. The paper says that anomalies hide in a crowd when
  a tree sees all rows. In made data they do, if the crowd is tight. On 32 real tables 256 rows a
  tree are better on 5, and all rows are better on 11.
- It takes 500 columns of flat noise well, if each tree picks its columns as the paper says. If the
  noise has long tails, as amounts of money do, that picks the noise.
- **A high score is not a useful list.** On ForestCover, with 0.88, the first 100 rows it lists have
  6 anomalies in them. On Smtp, with 0.91, they have none.

Press **Run All**. The first run downloads 15 MB. The rest takes about ten minutes on four cores.
