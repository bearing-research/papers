# Batch Normalization, rebuilt

Sergey Ioffe and Christian Szegedy, ICML 2015 ([paper](https://arxiv.org/abs/1502.03167)).

As a network learns, what each layer is given keeps changing, because the layers before it change.
*Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift* keeps
it steady: level every neuron's input, over the few examples at hand, to a mean of 0 and a spread of
1. Deep networks then learned many times faster, and nearly every network for pictures has used it
since.

This notebook writes it in a few lines, repeats the paper's test on digits, tries its larger claims
on small photos, and asks why it works.

**What came out**

- **On digits, with well-chosen rates, it is hardly faster.** At the plain network's best rate both
  read 95% right after 2,400 steps. At its own best rate the normalized one needs 1,920. It ends up
  better, with 97.6% right and not 97.2%. At a tenth of the rate it is nearly twice as fast, and the
  curves look like the ones in the paper.
- **It forgives a poor choice.** At 30 times the rate it still gets 96.6%, and the plain network
  only guesses. It also minds less how wide the first weights are.
- **On photos it is faster and better.** It is as good as the plain network ever gets after 5,500
  steps and not 18,500, and then goes on to 76% from 70%. That is three times as fast, and not 14
  times as on ImageNet.
- **Eight layers of sigmoids learn with it**, to 69% right. Without it they only guess.
- **Steady inputs are not why.** Put noise back in after the normalization, at the slow rate, and
  the inputs wander twice as far as in the plain network. It is still far faster.
- **It does not replace dropout here.** With only 5,000 digits to learn from, dropout helps both
  networks by about a point.

That steady inputs are not why it works was shown by
[Santurkar and others (NeurIPS 2018)](https://arxiv.org/abs/1805.11604), whose test with noise is
repeated here. That it needs more than a few examples at a time is from the first author himself
([Ioffe 2017](https://arxiv.org/abs/1702.03275)), and is not tested.
