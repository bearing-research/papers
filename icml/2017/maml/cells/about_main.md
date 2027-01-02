## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. No mark was changed.
What differs from the paper, and what was settled later:

- **The readers learned twice.** The first time they had 4,000 rounds of 32 tasks, and first
  weights drawn another way than in the authors' code. They named 94.7% right after one drawing and
  98.1% after five. The numbers here are from a second try, with first weights like the authors' and
  more rounds of fewer tasks.
- **Second derivatives** were on the list as a claim about characters, but the paper left them out
  for small photos only. The test stands under *beyond it*.
- **The rounds.** The readers see 4 tasks in each round, not 32, which makes a round more than ten
  times as fast. With convolutions and one drawing shown they learn for 60,000 rounds, as in the
  paper, with five shown for 8,000, and without convolutions for 40,000. The walkers learn for 60
  rounds, where the paper says up to 500 and the authors' code has 100. They see 40 places in each,
  as in the code; the paper says 20.
- **The size of the steps for characters** is 0.4 times the *sum* over the five characters, as in
  the authors' code. The paper says 0.4 and does not say of what.
- **The reward of the walkers** is minus the distance, as in the authors' code. The paper says minus
  the squared distance, but its numbers fit the distance.
- **Judging a character** uses all other drawings of it, 15 or 19 of each.
- **Five of 1,623 characters at a time.** The paper also has twenty at a time, left out for time.
- **Small photos** need pictures under the terms of ImageNet and long learning. **Running robots**
  need a simulator and long learning too.

A cell that says *not tested* is one that this notebook cannot answer.
