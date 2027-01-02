# Sanity Checks for Saliency Maps, rebuilt

*Sanity Checks for Saliency Maps* (Adebayo, Gilmer, Muelly, Goodfellow, Hardt and Kim, NeurIPS 2018,
[arXiv:1810.03292](https://arxiv.org/abs/1810.03292)).

A saliency map is a picture of where a network looked when it gave an answer. Many of them look
convincing. The paper asks a question so simple that nobody had asked it: does the map change when
the network knows nothing? Fill the layers with chance numbers, or teach the network nonsense, and a
map that stays the same cannot be a picture of what the network knows.

Here seven kinds of map are put to both tests, on the network the paper used for photos and on two
small ones, and then asked one thing more: do the maps that fail really miss what matters?
