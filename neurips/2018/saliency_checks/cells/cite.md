## Use it

- **Run the check before you trust a map.** It takes one wiped copy of your network, and it catches
  guided backpropagation at once.
- **Say how you compare.** With signs or without, guided GradCAM fails or passes.
- **Passing is not enough, and failing is not everything.** Others have argued about what the check
  can prove: [Yona and Greenfeld, 2021](https://arxiv.org/abs/2110.14297) on the task it is tried
  on, [Binder and others, 2023](https://arxiv.org/abs/2211.12486) on how the maps are compared.
- **Ready-made.** The authors' [code](https://github.com/adebayoj/sanity_checks_saliency), in
  TensorFlow. [Captum](https://captum.ai) has all these maps for PyTorch.
- **Cite the paper** for the idea: Adebayo and others, *Sanity Checks for Saliency Maps*, NeurIPS
  2018. Cite this notebook for the check.

*Data: weights of Inception v3 published by Google and timm, the Kodak photos, MNIST and
Fashion-MNIST.*
