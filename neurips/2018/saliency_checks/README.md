# Sanity Checks for Saliency Maps, rebuilt

*Sanity Checks for Saliency Maps* (Adebayo, Gilmer, Muelly, Goodfellow, Hardt and Kim, NeurIPS 2018,
[arXiv:1810.03292](https://arxiv.org/abs/1810.03292)): a picture of where a network looked should
change when the network knows nothing. Seven kinds of picture, or map, are put to that test in JAX,
on Inception v3 and on two small networks.

The first run downloads 150 MB and its packages. It takes about 15 minutes on four cores.

![Five kinds of map of a lighthouse, before and after the network is wiped](results/1.png)

## What came out

How much of a map is left when the last layer and the three blocks before it are filled with chance
numbers, as rank correlation with the map before, over ten photos:

| Map | With signs | Without |
|---|---|---|
| Slope | 0.02 | 0.33 |
| Smoothed slope | 0.01 | 0.25 |
| Picture times slope | 0.02 | 0.57 |
| Integrated gradients | -0.00 | 0.37 |
| GradCAM | -0.22 | -0.22 |
| Guided GradCAM | 0.63 | -0.02 |
| **Guided backpropagation** | **0.99** | **0.97** |

- **Guided backpropagation fails, as the paper says.** With the last 25 of 95 layers wiped its map
  is the same, and with 69 it is still 0.95 alike. Only when everything is wiped does it change.
- **Guided GradCAM: depends on how one looks.** Its signs stay, since they come from guided
  backpropagation. How strongly it marks each place does not, since that comes from GradCAM.
- **The slope and GradCAM pass.** The slope's signs are gone after the last layer.
- **Maps with the picture as a factor** lose their signs and keep their look in the small networks.
  For clothes, most of that look is the black around them: a picture times noise is 0.87 alike to
  the same picture times other noise, and only 0.31 where it is not black. On photos picture times
  slope keeps some of it (0.57), and integrated gradients hardly more than the slope (0.37).
- **Taught on nonsense**, a network of the same form has another slope. Guided backpropagation still
  shows the clothes (0.50), but hardly the digits (0.16).
- **One layer of chance does show edges**, but not by marking them more strongly. Its map varies
  more around an edge than around a flat place in 99 of 100 pairs, and is larger there in 41 of 100.
- **A map that fails is not one that finds nothing.** Painting over the tenth of a photo that guided
  backpropagation marks most takes the network's sureness from 0.86 to 0.59, as the slope's does.
  Tiles drawn by chance leave 0.74. An edge filter that knows nothing of the network leaves 0.56, so
  this is no proof that a map explains anything either.

## What it shows

- **A published network by hand.** Inception v3 is written out in 130 lines of JAX, and its
  weights are read from a file without the library they were made with.
- **Files pinned by their commit**: the weights, the names of the classes, the photos and the
  clothes.
- **Caching.** Change a figure or a claim and nothing is taught or wiped again.

## Data

- The weights of Inception v3 that Google taught on ImageNet, as
  [published by timm](https://huggingface.co/timm/inception_v3.tf_in1k).
- The [Kodak photos](https://huggingface.co/datasets/danjacobellis/kodak), handwritten digits
  (MNIST) and [clothes](https://github.com/zalandoresearch/fashion-mnist) (Fashion-MNIST).
