# Adam and AMSGrad, rebuilt

Sashank Reddi, Satyen Kale and Sanjiv Kumar, ICLR 2018 ([paper](https://arxiv.org/abs/1904.09237)).

Adam teaches most neural networks. *On the Convergence of Adam and Beyond* found a mistake in the
proof that it always gets to the best point, and built a problem with one number to learn where it
walks to the worst one. Its fix, AMSGrad, is one line long. The paper won one of the
conference's best paper awards.

This notebook walks the paper's two small problems for millions of steps, asks whether the Adam that
people use every day is safe, and compares the two rules on digits and photos.

**What came out**

- **Adam does walk to the worst point**, with every size of step, and AMSGrad to the best one.
- **Everyday Adam is not safe either.** With its usual memory of a thousand steps it still ends at
  the worst point if one slope in 101 is large, or fewer. A longer memory mends it, as others have
  since proved, but the memory needed grows much faster than the wait between large slopes.
- **For real networks the gain is small.** On digits the two are close, and each wins somewhere. On
  photos both fit equally well, and once they start to learn by heart, AMSGrad gets worse on new
  photos more slowly.

That Adam gets there once it remembers for long enough was shown by
[Zhang and others (NeurIPS 2022)](https://arxiv.org/abs/2208.09632).
