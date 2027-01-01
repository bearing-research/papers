## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **The networks learn for 1,000 steps**, which start three times as large as the paper's and fade
  to nothing. The paper's learn until they stop getting better.
- **This is the second run.** The first had a cheaper network, whose layers looked at every second
  place, and smaller steps. It named 84.6% right among twenty from one drawing. A trial on
  characters to learn from showed that these two were to blame. No mark was changed.
- **Each layer is leveled with the same numbers in every test**, those of a thousand drawings it
  learned from. A network then cannot peek at the other drawings of a test.

- **Each way is taught once.** The standard errors tell how much the games vary, not how much
  another start would, so a lead of a point or less may be chance.

A cell that says *not tested* is one where there was nothing simple to add.
