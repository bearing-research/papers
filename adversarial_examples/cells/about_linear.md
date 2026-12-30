## Too straight, or too curved?

Before this paper, strange answers were blamed on networks being too nonlinear. The paper says the
opposite. A straight line in 784 directions is enough: push every pixel a little the right way, and
the 784 small changes add up to a large one.

If so, a network's scores should change along the attack's line as straight lines do, and a wrong
answer should stay wrong further along. Three measures of that, and logistic regression on 3s and
7s, for which the attack is exact.
