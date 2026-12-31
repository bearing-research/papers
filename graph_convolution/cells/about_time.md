## Does its time grow with the links?

The paper times one round of training on random graphs with twice as many links as nodes, from a
thousand links to ten million. The nodes have no words, and the network learns 16 numbers for
each. A round is the way forward, the loss and the way back. Most of it runs on one core here.

The work for each link is always the same, but from 100,000 links to ten million a link takes
nearly three times as long, as the numbers no longer fit in the processor's own memory. The paper's
figure, from slower code, shows no such bend.

This was added later, as a test of the claim that time grows in line with the links, with a mark
set before: time as links to a power of at most 1.2. It came out at 1.22. As that says more about
the processor than about the method, the table of main claims leaves the claim untested.
