## Use it

- **Your own network.** `fast_sign(network, pictures, answers, eps)` is the attack, and
  `small_steps` the stronger one. Both need only the slope of the loss at each pixel, which every
  deep learning library gives.
- **Never judge a defence by the one-step attack.** A network trained on it looks safe against it,
  and is not. Try small steps, and examples made on another network.
- **Know how far is far.** On digits a pixel may move by 0.25 and people still read them. On clothes
  0.1 is already much.
- **Expect to pay.** Training on attacks made this network better on digits, but worse on clothes.
- **Cite the paper** for the idea: Goodfellow, Shlens and Szegedy, *Explaining and Harnessing
  Adversarial Examples*, ICLR 2015. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) of Zalando Research.*
