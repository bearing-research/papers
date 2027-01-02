# The Case for Learned Index Structures, rebuilt

Tim Kraska, Alex Beutel, Ed Chi, Jeffrey Dean and Neoklis Polyzotis, SIGMOD 2018
([paper](https://arxiv.org/abs/1712.01208)).

A database finds a row with an *index*, most often a B-tree. The paper asks what an index is, and
answers: a model. A B-tree takes a key and says where to look, and so can a formula learned from the
keys, which may be smaller and faster. Hash tables and Bloom filters, it says, can learn as well. It
started a line of research that goes on today.

This notebook builds the learned index, the B-tree, the hash and the Bloom filter, with up to 50
million keys, and asks what the paper did not: what if each lookup has to wait for the last, does a
plain table do as well, and what happens to keys that the model has not seen?

**What came out**

- **How much faster it is depends on what comes next.** If lookups can overlap, as in a loop over
  many keys, the learned index is 1.3 to 2.0 times as fast as the best B-tree. If a program needs
  each answer before it goes on, it is 1.7 times as fast on log-normal keys, 1.2 on longitudes, and
  no faster on edit times. The paper has 1.8 to 3.2.
- **It is small.** One that is as fast as the B-tree can be 11 and 13 times smaller on longitudes
  and log-normal keys, but only 3 times on edit times, where the B-tree is small already.
- **The hybrid is never worse than a B-tree, as the paper says.** It gives the parts that are hard
  to learn to one. On edit times that is 92% of the keys, and it is about as fast as the B-tree.
- **A plain table is a serious rival.** One that looks up the key's leading bits needs no learning.
  On edit times it is as fast or faster. On longitudes the learned index is 1.05 to 1.2 times as
  fast as a table no larger, and on log-normal keys, most of which share their leading bits, over
  twice.
- **As a hash function a model was no better than a random hash on any of our three sets,** and
  worse on edit times. The paper's gain on made-up keys comes back, and more, if they are made as it
  says: then two in three are next to each other, with nothing between.
- **The Bloom filter does better than in the paper.** At 1% false positives it is 54% smaller, where
  the paper has 36%. But asked about links from another place it is wrong twice as often as
  promised, and its network takes 21 microseconds an address where a plain filter takes 0.13.

Press **Run All**. The first run reads 330 MB, which takes about three minutes. The rest takes about
20 on four cores. Leave the computer alone meanwhile, or the timings suffer.
