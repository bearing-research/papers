## Use it

- **Your own classifier.** `Softmax(x, y)` learns to the bottom of the loss, `slope_at` is the
  slope on one new example, and `predicted(solve(slope))` says what taking each example out would
  do. `shortcut` does it without ever writing down the Hessian, which is the way for larger models.
- **To check labels,** sort by influence when the model bends to fit every example, and by loss
  when it is held back firmly. Try holding it back first: here that alone did more than checking a
  tenth of the mail.
- **For a group of examples,** add up their guesses for the order they come in, and not for how
  much will change.
- **For a neural network, test it.** Take a few examples out and learn on before you believe the
  rest.
- **Cite the paper** for the idea: Koh and Liang, *Understanding Black-box Predictions via
  Influence Functions*, ICML 2017. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges.
[Diabetes 130-US Hospitals](https://doi.org/10.24432/C5230J) of Clore, Cios, DeShazo and Strack (CC
BY 4.0), as [copied on Hugging
Face](https://huggingface.co/datasets/edithatogo/uci-diabetes-130-us-hospitals).
[Enron-Spam](https://www2.aueb.gr/users/ion/data/enron-spam/) of Metsis, Androutsopoulos and
Paliouras, as [copied on Hugging Face](https://huggingface.co/datasets/SetFit/enron_spam).*
