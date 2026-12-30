# Explaining and Harnessing Adversarial Examples, rebuilt

Ian Goodfellow, Jonathon Shlens and Christian Szegedy, ICLR 2015
([paper](https://arxiv.org/abs/1412.6572)).

Take a picture that a network reads rightly, change every pixel a little, and it gives a wrong
answer and is sure of it. That was known in 2013, and such pictures took long to find. *Explaining
and Harnessing Adversarial Examples* found a way to make them in one step. It also said why they
exist, and trained networks on them to resist.

This notebook writes the network, the attack and the training in a few lines each, and runs the
paper's tests on handwritten digits again. Then it asks what came later: a stronger attack, other
pictures, and whether the paper's reason is right.

**What came out**

- The attack works even better than the paper says. A network that gets 1.24% of new digits wrong
  gets every one wrong when attacked, and is 94% sure of those answers. The same pictures fool
  others that had no part in making them. A softmax classifier gets them all wrong too, but with the
  same wrong answer 58% of the time, where the paper has 85%.
- Training on attacked digits helps on plain digits, 1.24 to 1.15% wrong, and brings the attack down
  to 13%. Noise of the same size does neither.
- That safety is thin. Take forty small steps in place of one large one, no further from the
  picture, and the trained network gets 99.7% wrong.
  [Madry and others (2017)](https://arxiv.org/abs/1706.06083) showed this, and that training on the
  small steps holds up better.
- The reason holds only in part. Along the attack's line the wrong answers do stay wrong, but the
  scores bend near the picture, where the paper needs them straight, more than further out. And many
  pixels are not what it takes. With a sixteenth of them, fooling softmax takes a change only 1.4
  times as large, and fooling the maxout network one a third as large.
- The paper's one network that resists, because it is unsure when fooled, can be made sure. Within
  the same distance there are wrong answers it is 48% sure of on average, not 0%.
- On pictures of clothes, training on attacks costs accuracy: 11.3 to 13.6% wrong.
- On these digits a ruler defends better than the training does. Round every pixel to ink or no ink,
  and the one-step attack drops from 100 to 12%.
  [Xu and others (2017)](https://arxiv.org/abs/1704.01155) proposed this.

Not tested: convolutional networks on photos, the paper's panda among them.

Press **Run All**. The first run downloads 42 MB. The rest takes about an hour on four cores.
