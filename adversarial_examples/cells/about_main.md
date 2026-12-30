## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. What differs from the
paper, and what was settled later:

- **Two earlier runs were dropped.** In the first, networks got worse the longer they trained, on
  pictures set aside to check on. The settings were chosen again on such pictures, with plain
  networks and without looking at any attack, and the paper's own network now sees each picture 40
  times, not 20. In the second, rounding hid part of the slope wherever a network was very sure, so
  the attack was weaker than it should be: 97% fooled, not 100%. The table under *The attack* shows
  both.
- **No mark was changed, but verdicts were.** The first run had claims 1, 2, 3 and 5 in part and
  claim 4 not holding. The second had only claim 2 in part.
- The paper trains its network for far longer than here, and gets 0.94% wrong where this one gets
  1.24%. Its best result, 0.78%, needs one almost seven times as wide, which was not tried.
- The paper does not say how its RBF network was trained. This one has one template for each digit
  and a weight for each pixel, and gets 12.9% of new digits wrong.

A cell that says *not tested* is one that this notebook cannot answer. The last two claims need
other kinds of network.
