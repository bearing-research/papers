## Use it

- **Your own table.** Add it to `TABLES`, choose its settings with `choose`, and `results` gives the
  surprise and the misses on new rows for each way.
- **Your own sorter.** Train the same network five times, each from its own start, and average the
  chances they give. That is all there is to it. `measures` gives the three scores.
- **Compare fairly.** Give each way its own learning rate, and look at one network that is as large
  as the five together, and one with its heat fitted, before you credit the number of networks.
- **Cite the paper** for the idea: Lakshminarayanan, Pritzel and Blundell, *Simple and Scalable
  Predictive Uncertainty Estimation using Deep Ensembles*, NeurIPS 2017. Cite this notebook for the
  check.

*Data: tables of the [UCI Machine Learning Repository](https://archive.ics.uci.edu), from the
[code for the paper on dropout](https://github.com/yaringal/DropoutUncertaintyExps) by Gal and
Ghahramani. [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges,
[EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) of Cohen and others, and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) of Zalando Research.*
