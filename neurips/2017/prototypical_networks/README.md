# Prototypical Networks, rebuilt

*Prototypical Networks for Few-shot Learning* (Snell, Swersky and Zemel, NeurIPS 2017,
[arXiv:1703.05175](https://arxiv.org/abs/1703.05175)): know a new thing from one or five examples,
by the nearest average. Ten networks in JAX learn handwritten characters of fifty alphabets, and are
tested on characters they never saw.

The first run downloads 16 MB. The rest takes about an hour on four cores.

![Errors among twenty new characters, network by network](results/1.png)

## What came out

Drawings named right, in percent, averaged over a thousand games with new characters:

| | 5 characters, 1 drawing of each | 5 characters, 5 drawings | 20 characters, 1 drawing | 20 characters, 5 drawings |
|---|---|---|---|---|
| The paper | 98.8 | 99.7 | 96.0 | 98.9 |
| Here | 98.3 | 99.6 | 94.8 | 98.7 |
| Here, taught with 5 characters at a time | 96.7 | 99.2 | 90.1 | 97.4 |
| Matching networks, as first described | 85.6 | 90.2 | 67.9 | 74.4 |
| Matching networks, cosine times 10 | 96.3 | 99.1 | 89.3 | 97.0 |

These networks were shown one drawing of each character as they learned.

- **The method works as the paper says.** After a thousand steps it is within 1.2 points of the
  paper's numbers.
- **It beats matching networks, but not by as much as it looks.** Those compare by the cosine, which
  lies between -1 and 1, so a network that learns with it can never be sure. Multiplied by ten, as
  others have done since, it makes up most of the gap. The prototypes stay ahead by 5.5 points among
  twenty characters from one drawing, and by 1.2 from five. The paper's own matching networks reach
  93.8 and 98.5, so even these are weaker than those.
- **Teach with many characters at a time.** With 60 in place of 5, and as many drawings seen, it is
  4.7 points better among twenty and 1.6 among five.
- **As many drawings as in the test? Only from one.** To be tested with one, learn with one: that is
  1.4 points better. To be tested with five it makes no real difference.
- **New alphabets are harder.** With no character of their alphabets seen in learning, 92.5% are
  right among twenty. With other characters of theirs seen, 94.5%.
- **Each way is taught once.** Another start would move these numbers a little, so a lead of a point
  or less may be chance.

Not tested: the photos of a hundred things, which would take far longer, and the birds named from
descriptions, whose features could not be downloaded.

## What it shows

- **One function teaches them all.** The ten lessons are ten lines: how many characters, how many
  drawings, which distance.
- **Four networks at a time**, one on each core, with threads in one cell.
- **Caching.** Change a test, a claim or the figure, and no network learns again.

## Data

[Omniglot](https://github.com/brendenlake/omniglot) of Lake, Salakhutdinov and Tenenbaum: 1,623
characters, each drawn by twenty people.
