## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Two marks were made
stricter later, and none easier.
What differs from the paper, and what was settled later:

- **The exact machine** is ridge regression with the kernel, so that it differs from the random
  features in nothing else. The paper's are support vector machines, and some of their numbers come
  from earlier work. "The kernel itself" is the better of two kernels here, and for times the faster
  one.
- **The forests** have more rows than an exact machine can take here. Accuracy and speed are
  compared on 20,000 patches, and the random features get all 522,911 after that.
- **House prices** stand in for the paper's census data with 119 columns, which was not to be had.
  They come from the same census, with 16 columns.
- **The settings** to choose from were 21 at first, and are 66 now, for all four machines alike.
  They are chosen on 8,000 rows, not 2,000. On incomes three of the machines still take the least
  firm hold there is, so they might do a little better.
- **The two stricter marks** came after a code review of the first version. To be as accurate, the
  random features must also keep nine tenths of what the kernel gains over always answering the
  average, since a point is a lot for house prices. And one doubling of the forest must cut the
  errors by 35%, not 25, since the paper says up to 40.
- **The boosted trees** had one size at first, and lost on the forests. Now the best of three sizes
  is chosen on a tenth of the rows held back, and they win there too.
- **The setting for all the forests** was chosen on 50,000 patches in the first full run. There
  three of the four holds do equally well, and it took the least firm one, which is worse on all the
  patches. With it, grids got 4.8% wrong, 25 of them did much worse than 50, and *a modest number of
  grids is enough* did not hold. The setting is now chosen on 130,000 patches. That is a repair made
  after seeing a result, so it is told here.

A cell that says *not tested* is one that this notebook cannot answer.
