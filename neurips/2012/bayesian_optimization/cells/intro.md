# Practical Bayesian Optimization, rebuilt

Jasper Snoek, Hugo Larochelle and Ryan Adams, NeurIPS 2012
([paper](https://arxiv.org/abs/1206.2944)).

Every model has settings that someone must choose, and each choice may take hours to try. *Practical
Bayesian Optimization of Machine Learning Algorithms* let a small statistical model choose the next
try, and made that work with little care from its user. Much of today's tuning of settings comes
from it.

This notebook writes the method in NumPy and SciPy, and repeats four of its five tests: a hilly
function, the four settings of a model that reads digits, and two slow models whose results the
authors shared. Its rivals are another clever method,
and tries picked by chance.

**What came out**

- **The method works.** On the hilly function it is near the lowest point after 17 tries. The
  tree-Parzen method does not get there in 50, and by chance it takes about 100.
- **On the paper's own table for a model of topics** half of the searches find the best of 288
  settings within 16 tries. By chance that takes 144.
- **On the digits' settings everyone does well.** It is as good after 32 tries as the tree-Parzen
  method after 60, and a little better than twice as many tries by chance. The gaps are small.
- **Minding the clock pays.** Counting how long each try takes finds good settings in under half
  the time. Trying three at once is a little less than twice as fast.
- **Averaging over the belief's settings gains nothing certain here**, and neither does the paper's
  choice of kernel, even on the problem where the paper found it clearly ahead. One best guess and
  the usual kernel do about as well.

That tries by chance are hard to beat was shown by
[Bergstra and Bengio (JMLR 2012)](https://jmlr.org/papers/v13/bergstra12a.html) in the same year.
