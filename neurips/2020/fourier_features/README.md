# Fourier Features, rebuilt

*Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains* (Tancik
and others, NeurIPS 2020, [arXiv:2006.10739](https://arxiv.org/abs/2006.10739)): a small network
that is told a place learns a blur. Told the sines and cosines of many waves across the place, it
learns the details. The paper's curves, pictures and head scans are learned again in JAX, and then
once more without a network.

The first run downloads 11 MB and its packages. It takes about 45 minutes on four cores.

![A photo, a text and a head, as networks paint them that see the place in four ways](results/3.png)

## What came out

Scores are ten times the log of one over the mean squared error, so 10 more is an error ten times
smaller. A quarter of each picture's points are shown, and the points between them are scored.

| What the network sees | Photos | Paper | Text | Paper | Heads | Paper |
|---|---|---|---|---|---|---|
| The place itself | 19.8 | 19.3 | 14.2 | 18.4 | 19.2 | 16.8 |
| One wave a side | 20.9 | 21.7 | 15.9 | 20.5 | 29.5 | 23.3 |
| Waves along the sides | 24.4 | 25.0 | 23.0 | 27.6 | 30.3 | 26.9 |
| **Waves drawn from a bell** | **24.5** | 25.6 | **23.5** | 30.5 | **32.8** | 28.3 |

- **The order is the paper's** on all three. On photos the last two are as good as level: waves
  drawn from a bell are ahead on two photos of six. The numbers for text and heads are not to be
  compared with the paper's one by one: the pictures are others, and the heads are smaller.
- **A picture program does about as well.** Enlarging the points shown in the usual way, with cubic
  curves, gives 25.1 for photos and 24.0 for text. The network reaches 24.8 and 24.4 with four times
  as many points a step.
- **The network is needed.** The same waves added up, each with one weight, give 19.9, 15.1 and
  18.2.
- **The theory of very wide networks fits.** At the middle of the run its forecast of the error on a
  curve is within a third, for three weightings of the waves and for none. By the end it is off by
  up to 1.7 times.
- **Waves let it learn the fast parts of a curve, at a price.** With all waves alike, 1,600 times
  less is left of the fastest third than without waves, but between the points shown the network
  wiggles. With less of the faster ones it does best between them, and a sixth is left: more than
  the tenth that was asked for before the run.
- **Sixteen waves drawn by chance do as well as all 512** on two kinds of curve. On the smoothest
  kind their error is twice as large.
- **How widely the waves spread matters much**, and the shape they are drawn from matters little.

## What it shows

- **Theory next to the run.** The kernel of a very wide network takes a dozen lines, and its
  forecast is drawn over what the network did.
- **Pictures as the result**, next to the truth and with their scores.
- **Caching.** The networks that learned the pictures are kept while figures and claims change.

## Data

The [Kodak photos](https://huggingface.co/datasets/danjacobellis/kodak). Text and heads are drawn by
the notebook from the paper's description.
