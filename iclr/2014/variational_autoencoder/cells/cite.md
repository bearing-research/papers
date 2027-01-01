## Use it

- **Your own data.** `learn(by_bound, x, new, latent, millions, size)` takes rows of zeros and ones
  to learn from, new ones to watch, and gives the weights along the way and the bound. For other
  kinds of numbers, change `log_picture`: it is the only place that knows what a pixel is.
- **Draw something new.** Draw `z` from a standard normal, and hand it to the decoder as `draw_map`
  does.
- **Watch new examples.** With few to learn from, stop when their bound stops going up.
- **Cite the paper** for the idea: Kingma and Welling, *Auto-Encoding Variational Bayes*, ICLR
  2014. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) of Zalando Research.*
