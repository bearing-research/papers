## The trained shopper, without PyTorch

The authors trained two networks on 1,012 shopping trips by people. *BART* reads the instruction
and writes a search. *BERT* reads a page and each button on it, and says which one to press. Both
are used here with the authors' own weights, so nothing is trained. They are written out in JAX, in
about 150 lines, which keeps the download small and runs on a plain processor.
