## Use it

- **Your own model.** Write a *game*: a function that takes rows of 0s and 1s and says what the
  model answers when only the things with a 1 are known. Give it to `kernel_shap`, with how many
  things there are, how many runs you can afford and a random generator. With
  dozens of things or more, add `few=True`. For up to about 15 things use `exactly`.
- **For trees, use the authors' library.** [`shap`](https://github.com/shap/shap) has an exact way
  for them that takes millionths of a second.
- **Say what "not known" means.** Black, the average, another row, or a fitting row are four
  different questions, and the answers differ.
- **If columns go together, be careful.** What SHAP gives in practice is what the model used, not
  what the column tells about the world.
- **Cite the paper** for the idea: Lundberg and Lee, *A Unified Approach to Interpreting Model
  Predictions*, NeurIPS 2017. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and the
diabetes table of Efron, Hastie, Johnstone and Tibshirani, which comes with scikit-learn.*
