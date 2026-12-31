# Adam, rebuilt

Diederik Kingma and Jimmy Ba, ICLR 2015 ([paper](https://arxiv.org/abs/1412.6980)).

Training a network means taking many small steps downhill, and a method decides how long each step
is. *Adam: A Method for Stochastic Optimization* gives every weight its own length, from running
means of its past gradients and of their squares. It became the usual choice for training neural
networks.

This notebook writes Adam and the four methods it was compared with in a few lines each, repeats
the paper's comparisons on its data, and then asks what the paper did not: how much of the
result comes from the way steps shrink over time, how forgiving each method is, and where Adam
goes wrong.

**What came out**

- On digits Adam matches a well-tuned SGD, and both leave AdaGrad behind, as the paper says. But
  that is owed to its rule that every method's steps shrink with time. AdaGrad shrinks its own, so
  they shrink twice. Let them shrink once, and AdaGrad matches Adam and gets there sooner.
- On film reviews Adam matches AdaGrad, but not by leaving SGD far behind. The paper's figure has
  SGD about 45% higher. Here, with its momentum and step size searched, it is 4% higher, and all
  three get 11.4% of new reviews wrong.
- On a network, Adam does not pull ahead of the rest. The paper's figure runs for 200 passes, and
  after 50 its Adam is already 17% below the next best. Here, after 50, AdaGrad is 13% below Adam.
- The usual step size, 0.001, is within 3% of the best on the two simple problems. On the network
  a smaller one, 0.0003, ends at a third of its cost.
- Its other two claims that could be tested hold. Give each weight's gradient its own scale, and
  nothing changes, until gradients get about a million times smaller. And without its correction,
  the network that draws digits trains badly at three of five step sizes when beta2 is 0.9999.
- There is a simple convex problem on which Adam drifts to the worst point. That is known, and
  AMSGrad, the repair its finders proposed, does not.

The problem with the proof was found by
[Reddi, Kale and Kumar (2018)](https://arxiv.org/abs/1904.09237). That which method wins depends
on how they are tuned was shown by [Choi et al. (2019)](https://arxiv.org/abs/1910.05446) and
[Schmidt, Schneider and Hennig (2021)](https://arxiv.org/abs/2007.01547), on much larger
problems.

Press **Run All**. The first run downloads 53 MB. The rest takes about 50 minutes on four cores.
