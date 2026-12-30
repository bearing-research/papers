## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. What differs from the
paper, and what was settled later:

- **There was an earlier run, and its results were dropped.** Its networks got worse the longer
  they trained, on pictures set aside to check on. The settings were then chosen again on such
  pictures, with plain networks and without looking at any attack. The paper's own network now also
  sees each picture 40 times, not 20. No mark was changed, but verdicts did: in the first run claims
  1, 3 and 5 held in part and claim 4 did not hold.
- The paper trains its network for far longer than here, and gets 0.94% wrong where this one gets
  1.27%. Its best result, 0.78%, needs one almost seven times as wide, which was not tried.
- The paper does not say how its RBF network was trained. This one has one template for each digit
  and a weight for each pixel, and gets 12.9% of new digits wrong.

A cell that says *not tested* is one that this notebook cannot answer. The last two claims need
other kinds of network.
