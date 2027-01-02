# Auto-Encoding Variational Bayes, rebuilt

Diederik Kingma and Max Welling, ICLR 2014
([paper](https://arxiv.org/abs/1312.6114)).

Suppose every picture of a digit comes from a few hidden numbers that nobody wrote down. Can a
computer learn both to guess those numbers from a picture and to draw a picture from them?
*Auto-Encoding Variational Bayes* showed how to teach the two at once, with ordinary slopes. The
result is known as the variational autoencoder. Rezende, Mohamed and Wierstra
([2014](https://arxiv.org/abs/1401.4082)) found the same at about the same time.

This notebook writes the method out in JAX, next to the two older ways that the paper compares it
with, and lets all of them learn from the same digits.

**What came out**

- It beats *wake and sleep*, the older way to teach such a pair, with 3, 5, 10, 20 and 200 hidden
  numbers. After 10 million digits it is 8 to 14 nats ahead on new digits with up to 20, and 41
  with 200. It is ahead at every look after the first million, and on clothes too.
- With hidden numbers to spare it does not learn by heart, as the paper says. Given 200, it puts 61
  to use. But the spare ones are not free: on new digits 200 is still 4 nats behind 20.
- With only 1,000 digits it does learn them by heart. New ones get worse after about half a million
  seen with 20 hidden numbers, and after 2 million with 200. At its best 20 is ahead by 2.4 nats.
  If nobody stops them in time, 200 does far less harm.
- One random draw for each digit is nearly as good as ten. Ten stays ahead, by less than a nat.
- The older slope, which needs only a score, has at least 12,000 times the variance. A common way
  to calm it brings that down to between 480 and 1,120 times.
- New digits are more likely under its model than after wake and sleep, and than after *Monte Carlo
  EM*. With 50,000 to learn from, Monte Carlo EM starts 21 nats behind and is catching up: 3 are
  left at the end, where the paper's own runs go on for longer.

Not tested: the paper's pictures of a face, in greys. The place that keeps them could not be
reached.

Press **Run All**. The first run downloads 42 MB. The rest takes about an hour on four cores, and
up to 5 GB of memory.
