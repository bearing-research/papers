# Prototypical Networks, rebuilt

Jake Snell, Kevin Swersky and Richard Zemel, NeurIPS 2017
([paper](https://arxiv.org/abs/1703.05175)).

Show someone one letter of an alphabet they never saw, and they will know it again. *Prototypical
Networks for Few-shot Learning* taught networks to do this in the simplest way there is: average the
few examples of each new thing, and give a new drawing the name of the nearest average.

This notebook teaches ten networks on handwritten characters from fifty alphabets, tests them on
characters they never saw, and asks which of the paper's choices matter.

**What came out**

- **The method works as the paper says.** It names 94.8% right among twenty new characters after one
  drawing of each, and 98.7% after five. The paper has 96.0 and 98.9%.
- **It beats matching networks**, the best before it. Much of its lead goes once their cosine is
  multiplied by ten, but not all.
- **Teach with many characters at a time**, more than in the test. Showing just as many drawings as
  in the test matters only when that is one.
- **New alphabets are harder** than new characters of alphabets it has seen, by two points.

That the cosine needs to be multiplied was shown by
[Gidaris and Komodakis (CVPR 2018)](https://arxiv.org/abs/1804.09458) and
[Oreshkin and others (NeurIPS 2018)](https://arxiv.org/abs/1805.10123).
