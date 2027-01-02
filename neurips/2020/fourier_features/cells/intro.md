# Fourier Features, rebuilt

*Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains* (Tancik,
Srinivasan, Mildenhall, Fridovich-Keil, Raghavan, Singhal, Ramamoorthi, Barron and Ng, NeurIPS 2020,
[arXiv:2006.10739](https://arxiv.org/abs/2006.10739)).

Ask a small network "what color is the picture at this place?" and it learns a blur. The paper's fix
is one line: do not hand it the place, hand it the sine and cosine of many waves across the place.
The trick is the one behind the "neural radiance fields" that turn photos into scenes.

Here the paper's curves, pictures and head scans are learned again, and then the same waves are
tried without a network, and the pictures without waves or network.
