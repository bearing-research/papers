## Is it the number of pixels?

*Not in the paper.* Its argument is that the harm adds up over the pixels, so fewer pixels should be
harder to attack. Average the digits down to 14 by 14 and to 7 by 7, train again, and find the
smallest attack that works.

Others asked this before, with larger pictures, not smaller ones.
[Shafahi and others (2018)](https://arxiv.org/abs/1809.02104) copied every pixel of the digits
several times: plain networks were then easier to fool, though nothing about the data forces it.
[Simon-Gabriel and others (2018)](https://arxiv.org/abs/1802.01421) found the same for photos. Here
a coarser picture also loses detail, and the networks get more of them wrong to begin with.
