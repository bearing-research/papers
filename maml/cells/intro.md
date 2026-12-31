# Model-Agnostic Meta-Learning, rebuilt

Chelsea Finn, Pieter Abbeel and Sergey Levine, ICML 2017
([paper](https://arxiv.org/abs/1703.03400)).

A person who is shown one new letter knows it when they see it again. A neural network usually needs
thousands of examples. *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks*, known as
MAML, does not teach a network a task. It teaches it a start from which a few examples, and a step
or two of ordinary learning, are enough for the next task.

This notebook does that for three kinds of task: waves, handwritten characters nobody has shown the
network, and a walk to a place that it has to find. Then it asks whether learning to learn was
needed at all.

**What came out**

- **Waves work as in the paper.** Shown five points of a new wave, one step brings the error from
  2.77 to 0.54, and ten steps to 0.30. A start that learned all waves at once stays at 1.98. Shown
  only one half of a wave, the network gets the other half too.
- **It names 96.5% of new characters right after one drawing of each,** and 97.7% after five. The
  paper has 98.7 and 99.9. Our network learned from an eighth as many tasks, and from fewer still
  with five drawings.
- **Without convolutions** it gets 80 and 95%, where the paper has 90 and 97.5. That is ahead of the
  network with a memory after five drawings, but not after one.
- **Leaving out the second derivatives** makes it nearly twice as fast, but costs two points here.
  The paper tried it on small photos, where it cost almost nothing.
- **The walkers do as in the paper:** −13.0, −3.4 and −2.9 after one, two and three steps, against
  its −11.7, −3.3 and −3.2. A fresh one is still at −54 after three. But a start that learned all
  places at once, given a step that suits it, does just as well. In the paper it falls far behind.
- **Much of it needs no learning to learn** *(not in the paper)*. An ordinary network that learned
  to name the old characters, and then compares, gets 93% after one drawing. After five it gets
  98.2%, a little more than MAML does here. That this works well is known from [Chen and
  others](https://arxiv.org/abs/1904.04232) (2019) and [Tian and
  others](https://arxiv.org/abs/2003.11539) (2020).
- **The whole network has to learn, not only its last layer** *(not in the paper)*, if it has
  convolutions: 96.5 against 56%. Without them the last layer is enough. [Raghu and
  others](https://arxiv.org/abs/1909.09157) (2020) found it to be enough with convolutions too.

Not tested: small photos, which come under the terms of ImageNet and need long learning, and running
robots, which need a simulator.

Press **Run All**. The first run downloads 16 MB. The rest takes about an hour on four cores.
