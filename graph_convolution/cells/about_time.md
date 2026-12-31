## Does its time grow with the links?

The paper times one round of training on random graphs with twice as many links as nodes, from a
thousand links to ten million. The nodes have no words, and the network learns 16 numbers for
each. A round is the way forward, the loss and the way back. Most of it runs on one core here.

The work for each link is always the same, but on large graphs a link takes longer, as the numbers
no longer fit in the processor's own memory. The paper's figure, from slower code, shows no such
bend.
