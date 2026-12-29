# How a paper is scored

The score says how a paper's main claims held up when a lab tested them. It is not a judgment of
its authors, and it is not a measure of how good or useful the paper is. It belongs to one
rebuild: when two labs rebuild the same paper, each has its own score, with the lab's name.

1. **List the main claims.** The ones the paper puts first: in its abstract, its list of
   contributions, its conclusion, or its main table. Each one names where it comes from.
   Theorems are left out, since a proof is not something we measure. The list is
   written before the results are known, and the claims nobody could test stay on it.
2. **Test each one twice, where we can.** First on the paper's own setup: the same data and
   the same kind of model, though a model may be trained again. Then beyond it: other data,
   other random splits, newer models.
3. **Mark each test.** It holds, holds in part, or does not hold. A test counts only when the
   result behind the mark is published with it, so that anyone can check it.
4. **Score it out of 100.** Every paper starts at 50, which means nothing is known yet. A test
   that holds moves it up, and a test that does not hold moves it down by as much. A test
   nobody ran, or one that holds in part, leaves it where it is. If every test holds the score
   is 100, and if none does it is 0.

The numbers: a test that holds is worth 1, in part or not tested is worth a half, and does not
hold is worth 0. The score is the average over every main claim and both tests.

## Reading a score

- **The range says what is still open.** "65, 40 to 90 once everything is tested" means the
  tests not run yet could still take it anywhere from 40 to 90.
- **Small gaps mean little.** A paper has three to six main claims, so one test that goes from
  "in part" to "holds" is worth 4 to 8 points. Read two papers ten points apart as level.
- **A low score can be the rebuild's fault.** It may have something wrong, or had to use data
  that is not the paper's. Each paper's results say where that is so.
- **A paper is not scored** until at least half of its main claims are tested on its own setup.
- **The first three were listed late.** For Equality of Opportunity, Graph Convolutional
  Networks and Calibration, the main claims and the marks to pass were written after the
  results were known. For later papers the list comes first.

The other statements a rebuild checks, such as a count of links or a number in passing, are in its
results and do not count here.

If we have a claim, a test or a mark wrong, please
[open an issue](https://github.com/bearing-research/papers/issues). Authors are very welcome to.

## Where this comes from

Testing on the same setup and then beyond it follows what the National Academies call
[reproducibility and replicability](https://www.nationalacademies.org/read/25303/chapter/2).
[PaperBench](https://arxiv.org/abs/2504.01848) also averages marks over a list of what a paper
contributes. The Center for Open Science's
[SCORE project](https://www.cos.io/about/news/large-scale-collaboration-releases-new-findings-on-research-credibility)
warns that "there is no single indicator" of credibility, which is why the score comes with its
range, and with every test behind it.
