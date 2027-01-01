## When columns go together

By the paper's definition, what is not known is filled in to fit what is known. In practice SHAP
fills it in from any other row, as if columns had nothing to do with each other. The paper says so
(its equation 11), and most tools do it. Does it matter?

Here a model for how diabetes goes on, taught on 442 patients with ten columns, is explained both
ways for 40 of them. To fill in by the definition, the columns are taken to follow a bell curve
together, as [Aas and others](https://arxiv.org/abs/1903.10464) do.
