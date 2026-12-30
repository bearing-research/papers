### One change to LIME

The line has a constant in it. The authors' experiments set it to the plain mean of the model's
answers, over all the texts asked about, near or far. If that is a little off for the near ones,
every word gets some weight to make up for it, and words that do nothing push out words that do a
little. *Constant fitted* lets the line find its own. The
[package](https://github.com/marcotcr/lime) that the authors released later does so too.
