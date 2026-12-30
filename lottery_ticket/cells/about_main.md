## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. What differs from the
paper, and what was settled later:

- The networks train for 30,000 steps, not 50,000, and are checked every 200 steps, not every 100.
  The best step comes well before the end, but for the smallest networks without the ticket's
  places, where it came as late as step 28,000.
- The last claim is tested on networks trained for 50,000 steps. That was added after the first
  results, and it makes a verdict better. After 30,000 steps the tickets were ahead by 0.23 and
  0.34 points, but the whole network had only 99.83% of its own digits right, and the mark asks
  for 99.9%, as the paper says that they all know theirs. At the paper's own length it has 99.91%.
- One small network with new weights was trained for each ticket, not three.

A cell that says *not tested* is one that this notebook cannot answer. The two claims about larger
networks on photos need far more computing.
