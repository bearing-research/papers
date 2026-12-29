# Overcoming catastrophic forgetting in neural networks, rebuilt

James Kirkpatrick, Razvan Pascanu, Neil Rabinowitz and others, PNAS 2017
([paper](https://arxiv.org/abs/1612.00796)).

Teach a neural network one thing, then another, and it forgets the first. This paper's answer,
*elastic weight consolidation* (EWC), asks which weights the first task depends on, and holds
those in place with springs while the network learns the second. It is still a common
yardstick for newer methods.

This notebook rebuilds the paper's tests on handwritten digits in NumPy, down to its Figure 3,
and then asks what the paper did not: does it work on harder pictures, does it work when the
tasks ask for different answers, and what would the same memory do if it held old pictures
instead of springs? The paper's other half, ten Atari games, is not tested here.

**What came out**

- On the paper's test it works. After ten tasks in a row the network gets 95% right on
  average, against 78% when it is trained plainly. The paper reports 96.9%, from 25 times the
  training.
- The springs take 3.8 MB. The same 3.8 MB holds 487 old pictures of each task, and mixing
  those in does as well: 95%.
- On pictures of clothes, shuffled the same way, EWC loses 19 points between the second task
  and the tenth, and ends at 67%. The stored pictures end at 81%.
- With digits learned two at a time it fails. It ends at 20 to 23% right, however stiff the
  springs, and with no springs at all the network gets 20%. A hundred stored pictures of each
  task give 86%.

Two of these are known. That EWC fails when the tasks ask for different answers was shown by
[van de Ven and Tolias (2019)](https://arxiv.org/abs/1904.07734), and that a small store of old
examples does well by [Chaudhry et al. (2019)](https://arxiv.org/abs/1902.10486). The paper's
test on digits has been repeated before too, for one by
[Loke et al. (2025)](https://arxiv.org/abs/2507.10485).

Press **Run All**. The first run downloads 42 MB. The rest takes about ten minutes on four
cores.
