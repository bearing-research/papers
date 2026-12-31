# Deep Ensembles, rebuilt

Balaji Lakshminarayanan, Alexander Pritzel and Charles Blundell, NeurIPS 2017
([paper](https://arxiv.org/abs/1612.01474)).

A neural network gives an answer, and seems just as sure when it has never seen anything like the
question. How can it tell us that it does not know? In 2017 the best known way was to run one
network many times, each time with some of its numbers left out. *Simple and Scalable Predictive
Uncertainty Estimation using Deep Ensembles* had a plainer idea: teach the same network five times,
each from its own random start, and see where the five disagree.

This notebook does that with numbers and with pictures, next to that rival, and then asks what the
paper did not: is it the five networks, or only that there are five times as many weights?

**What came out**

- On eight tables of numbers, five networks are clearly less surprised by new rows than dropout on
  seven. On the smallest, with 308 yachts, they are clearly worse. The paper had them ahead there.
- Teaching a network to say how wide a spread to expect helps on five of the eight tables. On three
  of those the networks that never learned it are often sure and far off. On the two smallest tables
  they do better without it.
- On handwritten digits, ten networks make 1.36% mistakes where one makes 1.94%, and are far less
  often surely wrong. Most of the gain is there with five.
- With as many passes, dropout is worse on every measure of that kind, with either share of the
  numbers left out.
- Shown letters in place of digits, one network is right on only 61% of the pictures of which it
  says it is sure. With ten it is 79%. Dropout that leaves out half of the numbers does better at
  that, 84%, but makes about twice as many mistakes on the digits themselves.
- It is not the number of weights *(not in the paper)*. One network with as many weights as the five
  is no better than a small one on digits, and barely better on clothes. Telling a network to be
  less sure, by one number, closes about a third of the gap in surprise on digits and half of it on
  clothes. It mends no mistakes.

Not tested: street numbers and ImageNet, which need far more computing.

Press **Run All**. The first run downloads 60 MB. The rest takes about 40 minutes on four cores.
