# Understanding deep learning requires rethinking generalization, rebuilt

Chiyuan Zhang, Samy Bengio, Moritz Hardt, Benjamin Recht and Oriol Vinyals, ICLR 2017
([paper](https://arxiv.org/abs/1611.03530)).

A neural network has more numbers to set than examples to learn from, so it could simply remember
every example. The usual explanation was that something stops it. This paper gave networks photos
with random labels, where remembering is all there is to do, and they got every one right. So
whatever makes networks work on new pictures, it is not that they cannot memorize.

This notebook rebuilds that test for the paper's two plain networks, and its test of a much older
method that behaves the same way, in NumPy and SciPy. Then it asks what the paper did not: what
happens when some of the labels are wrong, as in real data? The paper's convolutional networks
and ImageNet are not tested here.

**What came out**

- The networks do memorize. They fit random labels on 50,000 photos to 99.0% and 99.9%, and are
  then right on 9 to 10% of new ones, which is chance. With the right labels they get 51% and 53%.
  All of it is within 1.5 points of the paper.
- Random labels take 2.8 times as long to fit as the right ones. The paper has 2 times.
- The older method, a kernel that fits all 60,000 digits exactly, gets 1.22% of new ones wrong.
  The paper has 1.2%.
- With right labels, holding the methods back gains little, as the paper says: nothing for the
  kernel on digits, 1.8 points on photos, and 0.3 for the network.
- With 40% of the labels made random it matters a lot. The kernel's error on digits halves, from
  10.7% to 5.4%. The network is best after 2 of its 47 passes, with 42% right, and
  ends at 32%.

That networks learn simple patterns first and remember the rest later was shown by
[Arpit et al. (2017)](https://arxiv.org/abs/1706.05394).

Press **Run All**. The first run downloads 155 MB. The rest takes about twenty minutes on four
cores, and 10 GB of memory.
