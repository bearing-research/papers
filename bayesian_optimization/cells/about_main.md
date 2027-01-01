## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **The settings for digits are in a grid.** The paper searched freely between its smallest and
  largest values. Here all 2,160 combinations are worked out first, and a search picks among them,
  so that each way can search many times. It also goes over the digits at most 100 times, where the
  paper allows 2,000, so that tries differ less in how long they take.
- **Seconds are those the processor spent**, not those on the clock, so that they do not depend on
  what else the machine was doing.
- **The tree-Parzen method is written out here**, after its paper and the settings of its usual
  library, and begins with 20 tries by chance as that does.
- **Two rivals were made stronger after the first run.** The one best guess was not always the best
  fit, and the tree-Parzen method threw away tries that fell off the edge. Both are mended. The
  results are those of the second run.
- **More starts than planned.** Each way first searched the digits' settings 20 times. That left so
  much to chance that it was raised to 60, and no mark was changed.

A cell that says *not tested* is one where there was nothing simple to add.
