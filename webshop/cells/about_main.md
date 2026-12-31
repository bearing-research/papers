## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. No mark was changed.
What differs from the paper, and what was settled later:

- **The search engine** is written again in NumPy, with Lucene's rules and the authors' settings.
- **The limits on the price** are drawn by chance in the authors' code, and their draw was not kept.
- **The trained shoppers** are the authors' weights, written out in JAX. They learned with pictures
  of the products and get a blank one here. Short trials came first, to settle how to run them. On
  all 500 instructions, a version that never saw pictures bought the right thing in 21.6% of trips,
  where the paper has 28.4. Another way to run the rewarded one gave 28.0%, but 61 of its trips
  never ended. Both now run as the authors' own test script does it.
- **The few lines of code** were not part of the first list. They were added before any score was
  seen, written once, and not changed.
- **What needs people, or more training,** is not tested: how well people do, a shopper that knows
  no language beforehand, and shopping on Amazon and eBay.

A cell that says *not tested* is one that this notebook cannot answer.
