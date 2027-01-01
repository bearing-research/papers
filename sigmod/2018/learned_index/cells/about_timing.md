## What is a lookup's time?

It depends on what comes next, and that turned out to matter more than anything else here. In a loop
of a million lookups, a processor starts on the next few before it has the answer to the first. If a
program needs each answer before it can go on, it cannot do that. So everything is timed both ways,
*one at a time* and *overlapping*. The paper does not say which it measured. Our list of claims,
written before the first result, says one at a time, and that is what counts below.
[Marcus and others (2020)](https://arxiv.org/abs/2006.12804), one of the paper's authors among them,
found that making lookups wait slows learned indexes by about half, and B-trees hardly.
