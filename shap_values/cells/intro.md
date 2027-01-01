# SHAP, rebuilt

Scott Lundberg and Su-In Lee, NeurIPS 2017 ([paper](https://arxiv.org/abs/1705.07874)).

A model says that you will not get the loan. Which of the things it knows about you did that, and by
how much? *A Unified Approach to Interpreting Model Predictions* answers with a way to share out
credit fairly that is from game theory and from 1953, and shows how to find the shares for any
model without trying everything. Its method, SHAP, is now one of the most used ways to explain a
model.

This notebook writes its methods and their rivals in a few lines each, repeats the paper's tests,
and then asks what the paper left open: what happens when the things a model knows go together?

**What came out**

- **Kernel SHAP** comes near the true shares with far fewer questions than taking random orders.
  After 200 questions it is off by 16 and 4% of all credit on two small trees, and random orders by
  32 and 62%.
- On the tree with 100 columns that is mostly because it first drops most of them with a lasso, a
  step that the paper names only in passing. Without it, it is off by 607% after 200 questions. LIME
  is off by 215%, and with the same lasso by 15%.
- SHAP gives the credit that people gave in the paper's two stories. LIME and the first DeepLIFT do
  not.
- To turn an 8 into a 3, SHAP finds the best pixels, but LIME is almost as good: it moves the
  network's mind by 32.1, and SHAP by 32.5. Bringing DeepLIFT nearer to SHAP does not help it here.
- One way back through a network gives nearly the same picture as Kernel SHAP, more than a
  thousand times as fast.
- **When columns go together, the definition and the practice part ways.** The paper defines SHAP by
  what a model expects given what is known, and then computes it as if columns had nothing to do
  with each other. On real patients the two put the same column first for 24 of 40, and put 31% of
  the credit on different columns.

That the two ways of filling in answer different questions has been shown by
[Janzing and others (2020)](https://arxiv.org/abs/1910.13413),
[Sundararajan and Najmi (2020)](https://arxiv.org/abs/1908.08474) and
[Aas and others (2021)](https://arxiv.org/abs/1903.10464), whose way to fill in is used here.
