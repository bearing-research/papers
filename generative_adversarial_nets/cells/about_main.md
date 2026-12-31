## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Three marks became
stricter after it: the first test must also pass with 5,000 points, the judge's answers must be
within 0.05 of one half on average, and not only their average, and a judge that stands still must
also do worse than a short game.
What differs from the paper, and what was settled later:

- **The settings for digits** are the ones the authors published with their code: the same layers,
  first weights, steps and numbers left out. How long the authors
  played is not in the code or the paper.
- **The games were played three times.** The first had two settings wrong: how fast the steps gain
  speed, and the judge's slopes, which were twice as large. No game with the usual goal fell apart,
  and the long one scored 158. In the second the settings were right, but the maker moved after the
  judge, as the paper writes it, and the long game fell apart. Now both move at once, as in the
  authors' code. In both earlier runs raising log D gave slopes 13 to 16 times as strong.
- **A longer game** of 120,000 rounds, from the same start, was played outside the notebook. It
  scored 166 after 48,000 rounds, 181 after 96,000 and 187 at the end.
- **How often a game falls apart** was tried outside the notebook, for 5,000 rounds: one of six
  starts when both move at once, one of three when they take turns.
- **The points on a line and in a plane** are not in the paper, which only draws its idea. They have
  small networks that learn with Adam, which came after the paper.
- **How many points** the first test compares was left open in the list. Each number is the average
  of 20 draws.
- **The other goal** gets two sizes of steps, since with the authors' own it can fly apart.
- **Faces** are not public, and for small photos the paper gives no number.

A cell that says *not tested* is one that this notebook cannot answer.
