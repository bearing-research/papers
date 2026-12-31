# Model-Agnostic Meta-Learning, rebuilt

*Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks* (Finn, Abbeel and Levine, ICML
2017, [arXiv:1703.03400](https://arxiv.org/abs/1703.03400)), known as MAML: do not teach a network a
task, teach it a start from which a few examples and a step or two are enough for the next one. Here
it is in JAX, for waves, for handwritten characters nobody has shown it, and for a walker that has
to find a place.

The first run downloads 16 MB. The rest takes about an hour on four cores.

![What a few steps on a few points do to each start](results/1.png)

## What came out

| | The paper | Here |
|---|---|---|
| A new wave, 5 points, error after one step | 0.67 | 0.54 |
| The same from a plain start | 2.41 | 2.45 |
| New characters, right after one drawing of each | 98.7% | 96.5% |
| Right after five | 99.9% | 97.7% |
| Without convolutions, one and five | 89.7%, 97.5% | 79.9%, 95.5% |
| A new place, reward after one, two, three steps | −11.7, −3.3, −3.2 | −13.0, −3.4, −2.9 |

- **Waves work as in the paper.** Shown one half of a new wave, the network gets the other half too.
- **It learns new characters quickly, but less well than the paper's.** Our network learned from an
  eighth as many tasks, and from fewer still with five drawings.
- **Leaving out the second derivatives** makes it nearly twice as fast, but costs two points here.
  The paper tried it on small photos, where it cost almost nothing.
- **The walkers do as in the paper,** and far better than a fresh one. But a start that learned all
  places at once, given a step that suits it, does just as well. In the paper it falls far behind.
- **Much of it needs no learning to learn** *(not in the paper)*. An ordinary network that learned
  to name the old characters, and then compares, gets 93% after one drawing and 98.2% after five.

Not tested: small photos, which come under the terms of ImageNet and need long learning, and running
robots, which need a simulator.

## What it shows

- **Second derivatives in one line.** In JAX, the slope of a function that takes a slope itself is
  `jax.grad` twice.
- **`# @fetch`** keeps the downloads, and `# @timeout` gives the long cells their time.
- **Caching.** Every start is a stored result. Change a figure or a claim, and nothing is learned
  again.

## Data

[Omniglot](https://github.com/brendenlake/omniglot) of Lake, Salakhutdinov and Tenenbaum, MIT
license.
