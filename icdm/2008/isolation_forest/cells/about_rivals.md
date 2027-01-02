## What it is compared with

The paper's three rivals, and one more. *Distance* is the average distance to the five nearest rows,
which is what the paper's ORCA looks for, here worked out exactly. *LOF* asks how much emptier it is
around a row than around its neighbors. The *random forest* learns to tell the table from rows made
up at random. *Histograms* are not in the paper: how rare is a row's value in each column alone,
added up
([Goldstein and Dengel, 2012](https://dfki.de/fileadmin/user_upload/import/6431_HBOS-KI-2012.pdf)).

Below, the area under the curve: the chance that an anomaly scores higher than an ordinary row. 1 is
perfect, 0.5 is guessing. As in the paper, LOF sits out the largest tables, and the random forest
all but the smallest. LOF is thrown off by equal rows, and its library warns of that on some of the
tables, so its scores may be lower than it deserves.
