# Adam, rebuilt

*Adam: A Method for Stochastic Optimization* (Kingma and Ba, ICLR 2015,
[arXiv:1412.6980](https://arxiv.org/abs/1412.6980)): give every weight its own step length, from
running means of its past gradients and of their squares. It became the usual way to train neural
networks. Adam and the four methods it was compared with, written out in NumPy, compared again on
the paper's data with the step size searched for each, and then tried where the paper did not look.

The first run downloads 53 MB. The rest takes about 26 minutes on four cores.

## What came out

Training costs at the end, each method at its best step size. The paper prints no numbers, so its
own are read off its figures. It trains on the reviews for about 175 passes, this for 60.

| | Adam | SGD with momentum | AdaGrad | RMSProp | AdaDelta |
|---|---|---|---|---|---|
| Digits, the paper | 0.255 | 0.265 | 0.46 | | |
| Digits, steps shrink as the paper says | 0.245 | 0.245 | 0.297 | 0.254 | |
| Digits, steps do not shrink | 0.248 | 0.249 | 0.246 | 0.256 | |
| Film reviews, the paper | 0.24 | 0.35 | 0.245 | 0.26 | |
| Film reviews, the better of both ways | 0.251 | 0.261 | 0.252 | 0.273 | |
| Network, the paper after 15 passes | 0.052 | 0.067 | 0.061 | 0.051 | 0.085 |
| Network, 15 passes | 0.029 | 0.041 | 0.028 | 0.041 | 0.038 |

- **AdaGrad is slow on digits because its steps are shrunk twice.** The paper divides every step by
  the root of the count of steps. AdaGrad already does that itself. Without the extra shrinking it
  matches Adam, on digits and on reviews, and gets there sooner.
- **SGD is not far behind on sparse data.** With its momentum and step size searched it ends 4%
  above Adam, where the paper's figure has about 45%. All three get 11.4% of new reviews wrong.
- **On a network, Adam and AdaGrad tie after 15 passes.** AdaGrad leads until then, and Adam is
  gaining on it. The paper trains for 200 passes, and most of Adam's lead there comes later, so
  this checks only the start.
- **The usual step size, 0.001, is good but not always best.** It is within 3% on the two simple
  problems. On the network, 0.0003 ends 38% lower.
- **Other methods are as forgiving.** Of 40 step sizes, 11 are good with Adam and 10 with SGD.
- **Scale does not matter, down to a point.** A scale of its own for each weight, 0.01 to 100,
  changes nothing. Gradients a million times smaller raise the cost by 17%, as epsilon takes over.
- **The correction is needed.** Without it, at a beta2 of 0.9999, three of five step sizes train
  badly.
- **Adam does not always get there.** On the convex problem of
  [Reddi, Kale and Kumar (2018)](https://arxiv.org/abs/1904.09237) it drifts to the worst point.

Not tested: convolutional networks, and the comparison with SFO.

## What it shows

- **Many step sizes in one run.** Each logistic regression trains twenty at once, side by side in one
  array, on the same batches.
- **`# @fetch`** keeps the downloads, and `# @timeout` gives the long training runs their time.
- **Caching.** The training runs are stored results. Change a figure or a claim and nothing trains
  again.

## Data

MNIST, by LeCun, Cortes and Burges, from the copy PyTorch uses. The
[Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) (Maas et al., 2011)
from [Stanford NLP's copy](https://huggingface.co/datasets/stanfordnlp/imdb) on Hugging Face.
