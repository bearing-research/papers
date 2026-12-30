## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Four things were
settled later. None of them makes a verdict better for the paper:

- An explanation of a decision tree has at most ten words. Counted as the authors' code does, with
  the whole review where LIME has none, the first claim would hold in full.
- Choosing between two models has a mark for books and one for DVDs. On books LIME's lead over
  greedy is 2 and 4 points, on DVDs 13 and 20. With 120 pairs of each kind, a lead is known to
  within about 5 points either way, so the one on books may well be larger or nothing. From 15
  seen on, greedy with the submodular pick is ahead there.
- The claim about the submodular pick is about LIME, as in the paper. That it gains more at 5
  seen than at 10 was added to its mark. With greedy on DVDs it does worse than a random pick, at
  54% against 57% with 10 seen.
- The two runs that are compared for sampling noise use reviews of at least 20 words, as in a
  shorter one ten words are half of it.

A cell that says *not tested* is one that this notebook cannot answer: two claims need people, or
an eye for pictures, and for the submodular pick there was nothing simple to add.
