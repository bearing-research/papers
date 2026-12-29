## When some labels are wrong

The paper finds that regularization hardly matters: the kernel does as well without any, and the
networks lose a point or so. All of that is with the right labels. Real data has mistakes in it.

So here both are tried with 40% of the labels made random. The kernel gets *ridge*
regularization, which lets it miss a label when fitting it would cost too much, at seven
strengths. The network gets the simplest kind there is: stop early.

The best strength, and the best moment to stop, are picked on the new pictures themselves, for
right and wrong labels alike. So the gains are the most that could be had.

That kernels which fit wrong labels exactly still do better than chance is known
([Belkin et al., 2018](https://arxiv.org/abs/1802.01396)), and so is that networks learn the simple
patterns first and remember the rest later
([Arpit et al., 2017](https://arxiv.org/abs/1706.05394)).
