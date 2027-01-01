## Sharing out the credit

A model gives an answer. How much of it is due to each thing it was told? Ask it again with only
some of them known, in every order of adding them, and give each the average of what it adds. Those
are **Shapley's values**, from a paper of 1953 on games. They add up to the whole answer, and two
things that always do the same get the same.

There are $2^M$ sets of $M$ things, so one cannot ask about all. Here are three shortcuts:

- **Shapley sampling**, from before the paper: take some random orders.
- **LIME**, also from before: ask about random sets, and fit a straight line through the answers.
  Sets near the full one count more.
- **Kernel SHAP**, the paper's: the same line, but with the weights for which it gives Shapley's
  values. The smallest and the largest sets count most.

A thing that is not known has its average value, or black for a pixel.

Below are the two stories that the paper told to people. A patient's sickness score is 5 with fever
or a cough, but 2 with both. And three men earn as many dollars as the best of them has right
answers. What is each to be credited with?
