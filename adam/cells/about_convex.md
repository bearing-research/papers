## Does it always get there?

The paper has a proof that Adam gets as good as the best fixed answer on any convex problem.
[Reddi, Kale and Kumar (2018)](https://arxiv.org/abs/1904.09237) found the proof wrong, and gave a
problem with one number to choose. One time in 101 it gets a large push to the left, the other
times a small one to the right. The large ones win on average. Adam divides them by their own
size and forgets them soon after.
