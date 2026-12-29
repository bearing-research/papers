## The method

Every weight of a trained network gets a spring that pulls it back to where it was. The
springs differ: a weight that moves the network's answers a lot gets a stiff one, and a weight
that hardly matters stays free for the next task. The paper calls this *elastic weight
consolidation* (EWC).

What makes a weight matter is the diagonal of the *Fisher information*: change the weight a
little, and how much do the network's answers change? After each task it takes one look at
some of that task's pictures. After that the pictures can go.

The network is small: two hidden layers of 400 units, as in the paper's first figure, trained
by plain gradient descent. The two cells below are all of it.
