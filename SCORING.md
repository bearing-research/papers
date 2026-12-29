# How we say whether a paper held up

A rebuilt paper gets a word, and the counts behind it. The word says what came out when the
paper's main claims were run again. It is about the rebuild, not about the paper's authors.

1. **List the main claims** from the paper's abstract, contributions, conclusion and main
   table, before the results are known. Theorems are left out: a proof is not something we
   measure.
2. **Test each one on the paper's own setup**: the same data and the same kind of model, though
   a model may be trained again. It holds, holds in part, or does not hold.
3. **Give the word from the claims that were tested, and only those.**

| Word | When |
|---|---|
| Held up | every main claim tested holds |
| Mostly held up | at least half hold, and none fails |
| Mixed | anything between |
| Did not hold up | more than half fail |
| Too early to say | under half of the main claims are tested |

Two things are shown beside the word and never change it:

- **What was not tested.** That is about our work so far, not about the paper.
- **What happened beyond the paper's setup**: other data, other splits, newer models. A paper
  from 2017 is not less reliable because a network from 2022 behaves another way, but readers
  want to know.

Lists sort by the word, then by how many main claims were tested, then by year. Papers too
early to say come last.

Two cautions:

- **A miss can be the rebuild's fault.** It may have something wrong, or had to use data that is
  not the paper's. Each paper's `RESULTS.md` says where that is so.
- **The first three were listed late.** For Equality of Opportunity, Graph Convolutional
  Networks and Calibration, the main claims and the marks to pass were written after the
  results were known. For later papers the list comes first.

The other statements a rebuild checks, such as a count of links, are in its `RESULTS.md` and do
not count here. If we have a claim, a test or a word wrong, please
[open an issue](https://github.com/bearing-research/papers/issues). Authors are very welcome to.
