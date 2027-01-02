# Poincaré Embeddings, rebuilt

*Poincaré Embeddings for Learning Hierarchical Representations* (Nickel and Kiela, NeurIPS 2017,
[arXiv:1705.08039](https://arxiv.org/abs/1705.08039)): a tree of 82,115 nouns placed in a ball where
distances grow toward the rim, in as few as five dimensions. The learning is written out in numba,
for the ball and for three kinds of flat space.

The first run downloads 11 MB and its packages. It takes about an hour on four cores.

![Mammals in a disk, and how well each space gives back the tree](results/1.png)

## What came out

MAP says how well the places give back the tree: for each noun, whether everything above it comes
first when all others are put in order of distance. 1 is best.

| All nouns | Here, 5 dimensions | Paper | Here, 10 | Paper |
|---|---|---|---|---|
| **Ball** | **0.703** | 0.823 | **0.753** | 0.851 |
| Flat, kept in a ball of size 1 | 0.011 | 0.024 | 0.037 | 0.059 |
| Flat, let free | 0.017 | | 0.029 | |
| Flat with a shift | 0.505 | 0.517 | 0.639 | 0.503 |

- **In few dimensions the ball is far ahead**, as the paper says. Flat space has no room for the
  tree there, whether its places are kept in or not.
- **Five dimensions of it beat 200 flat ones** kept in a ball of size 1: 0.703 and 0.209 (the paper
  has 0.823 and 0.168).
- **With more room, flat space let free comes close.** In 50 dimensions flat space reaches 0.642 and
  the ball 0.754, and a noun's true parents come at place 6 on average in flat space, at 20 in the
  ball. For the mammals alone, 200 flat dimensions do better than 5 of the ball (0.993 and 0.948).
- **The low numbers for flat space have a reason.** Kept inside a ball of size 1, 200 dimensions
  reach 0.402 on the mammals. Let free, 0.993.
  [Bansal and Benton](https://arxiv.org/abs/2109.07488) found this for the nouns in 2021.
- **The shift is the strongest rival.** Here a noun plus one fixed step has to land near what is
  above it. On all nouns the ball wins. On the mammals, learned to the end, the shift does: 0.998 in
  5 dimensions.
- **Links left out** are guessed far better in the ball: in 5 dimensions 0.465, next to 0.243 with
  a shift and 0.011 kept in.
- **How much is a dog an animal?** The ball agrees with people better than flat space does: rank
  correlation 0.557 and 0.467 over about 2,000 pairs of nouns. The paper has 0.512 and 0.389.
- **General words near the middle:** yes, if general means that many nouns lie below (rank
  correlation 0.76). Depth in the tree does not show: in the end four nouns in five lie against the
  rim, and the correlation is 0.09. With 600 rounds in place of 1,500 it was 0.41.

## What it shows

- **Long loops in numba.** Each round goes through 743,241 pairs one at a time, about a second on
  one core. Four runs go side by side.
- **WordNet read from its own file**, without a library.
- **Caching.** The places are learned once. Each question asked of them later takes seconds.

## Data

[WordNet 3.0](https://wordnet.princeton.edu), of Princeton University, and the HyperLex pairs, from
[hypernymysuite](https://github.com/facebookresearch/hypernymysuite).
