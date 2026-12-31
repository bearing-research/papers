## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. No mark was changed.
What differs from the paper, and what was settled later:

- **More hidden numbers.** The paper says only that more of them do not lead to more overfitting,
  and that much holds: 200 are less far ahead on their own digits than 20. The mark asks for more,
  that new digits do not lose out by over 1 nat, and they lose 4.3. The digits learned from lose
  out as well, so this is not overfitting.
- **How long.** The paper goes on to 100 million digits seen. A trial here stopped at 5 million,
  where 200 hidden numbers were still gaining, so every run was made twice as long before the
  results below. The clothes stop at 5 million, and one draw against ten at 2 million.
- **The digits** are turned into ink and no ink once, with each grey as the chance of ink. The
  paper does not say how it treats greys, so the numbers here are for comparing ways, not for
  comparing with its figures.
- **How likely a digit is** comes from a grid and weighted draws, not from the paper's own
  estimate. It was checked against 400,000 plain draws. 300 digits of each kind are judged.
- **The slope with the others' average taken off** and **the clothes** were added after the trial,
  with the same marks.

A cell that says *not tested* is one that this notebook cannot answer.
