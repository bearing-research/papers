## The main claims, tested

These are the claims the paper itself puts first: in its abstract, its list of contributions,
its conclusion, or its main table. The knowledge graph, NELL, is not in the same place as the
others, so it is not tested.

Each is tested on the paper's own setup where it can be, and then beyond it. The catalog's word
for how the paper held up comes from the first of the two, as [SCORING.md](https://github.com/bearing-research/papers/blob/main/SCORING.md) says.
A claim nobody tested does not count.

The claim about time was first tested in a later review, without its words "and it trains fast",
which the abstract does not say. The mark set before that was a power of 0.8 to 1.2, from 100,000
links up. One run gave 1.22 and the next 1.18, so the mark would have let chance decide. It is now
stricter, 0.9 to 1.1, and also asked of the paper's whole range, from a thousand links. There the
claim passes, and on large graphs alone it does not, on either run. The bend comes from the
processor's memory, and so differs from one machine to the next.
