## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. No mark was changed.
What differs from the paper, and what was settled later:

- **The network** learns for 6,000 steps and a little more, not 500,000. A second way to go on
  without a picture, with steps that look at every digit, was tried and dropped, because it was
  unstable. So was the plan to train again from a new start, which takes too long.
- **The mail** needs a setting that the paper does not give, how firmly the weights are held back.
  Some results at several settings had been seen before the way to choose it was fixed: the one that
  comes closest to the paper's own scores, before any mail is checked. The test beyond the paper was
  to be on digits with wrong labels, and is on another mailbox. The repeats are 10, not 40.
- **The patients** have 159 columns here and 127 in the paper, which does not list its own or say
  how they were scaled. The way used for the test was chosen before the result. Three others were
  tried after a code review asked, and the table under *Four children in twenty thousand patients*
  has them all.
- **The two tests on photos** need a large network trained on ImageNet.

A cell that says *not tested* is one that this notebook cannot answer.
