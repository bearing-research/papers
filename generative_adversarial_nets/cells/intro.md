# Generative Adversarial Nets, rebuilt

Ian Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley, Sherjil Ozair, Aaron
Courville and Yoshua Bengio, NeurIPS 2014 ([paper](https://arxiv.org/abs/1406.2661)).

How do you teach a network to make things that look real? Let it play against a second one that
tries to tell real from made. When the second can no longer say, the first is done. The idea of this
paper was behind most made faces and pictures for years after it.

This notebook writes the game out in JAX. First it plays where the truth can be counted, for points
on a line and in a plane. Then it plays for handwritten digits, with the settings that the authors
published.

**What came out**

- **The game works for points, up to a closer look.** Compared 1,000 at a time, the made points are
  at most twice as far from real ones as real ones are from each other, in ten of ten games. At
  5,000 a small difference shows, and only four of the ten pass.
- **The judge ends up saying one half to everything.** That does not mean that nothing is left to
  see. For points in a plane, a new judge taught from nothing tells real from made 52 to 58% of the
  time.
- **The judge is not near its best on the way,** which the paper's proof needs. On a line the best
  judge can be counted, and the correlation with it stays below 0.5 in the second half. By then
  there is little left to find, and the judge is off by about 0.02.
- **The goal matters, but less than we asked for.** Raising log D gives slopes about 7 times as
  strong early on, and our mark, set before, was 10. With the other goal the score never rose, in
  two games out of two.
- **The digits score lower than the paper's:** 164 after 40,000 rounds, where the paper has 225.
  Played three times as long outside the notebook it gets 187, and is still rising slowly. How long
  the authors played is not known.
- **One of three games falls apart.** With the authors' settings, one start ends up making the same
  few dots whatever the noise. The paper warns of this for a maker that learns too often, but here
  both learn equally often.
- **It does not copy.** Its digits are farther from the nearest digit it learned from than new real
  ones are.
- **In the games that work it makes all ten digits** *(not in the paper)*, though too many ones, and
  no digit less than 5.6% of the time.
- **A maker that takes 20 steps for each of the judge's** makes one thing again and again, as the
  paper warns. But so does a game that stops after as few steps of the judge, so this says little.
- **The score is a poor one** *(not in the paper)*. A list of 1,000 averages of digits scores 284,
  and real digits 246. [Theis and others](https://arxiv.org/abs/1511.01844) showed this in 2016.

Not tested: faces, which are not public, and small photos, for which the paper gives no number.

Press **Run All**. The first run downloads 12 MB. The rest takes about 40 minutes on four cores.
