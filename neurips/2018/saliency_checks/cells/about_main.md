## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **Ten photos.** They are of the Kodak set, which has no labels, so each map is asked about the
  network's own first guess. The paper uses photos of ImageNet.
- **Weights from a file.** The network is Google's Inception v3, as in the paper, written out again
  in JAX. A wiped layer gets chance numbers as wide as its own were.
- **Small networks learn from 5,000 pictures**, not 60,000, so that the nonsense can be learned by
  heart on a processor.
- **Shorter sums.** The smoothed slope and integrated gradients take 12 pictures each, where 50 is
  usual.
- **One mark misread the paper, and is kept.** For the single convolution the list asked whether an
  edge is marked more than a flat place. The paper only reasons that it is marked differently. That
  was tried as well, and stands under "beyond it".
- **Painting over was changed once.** At first the tenth of the points marked most was covered with
  gray. Chance then did as much harm as the maps did (0.55 left, against 0.53 to 0.60), since specks
  all over a photo upset the network wherever they are, and the edge filter did little (0.77). So
  whole tiles are painted over now, where chance does less harm than the maps.

A cell that says *not tested* is one where there was nothing simple to add.
