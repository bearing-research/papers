## What the fix costs

RG and WS ask if words that people find alike have like vectors. MSR and Google are analogies. The
paper checks the first three, and none moves by half a point. Google's questions about family do
move: they lose 7.1 and 6.1 points. *Not equalized* leaves out the second step of the hard fix, the
one that rewrites pairs, and with it nearly all of the loss.

The scores themselves are higher here than the paper's 62.3, 54.5 and 57.0, and it does not say how
it scored them. Questions with a word the embedding lacks are left out here. Counted as misses, they
would bring the scores to 55.2, 51.7 and 49.5, so that is not the whole reason.

Then the soft fix again, stronger. At 1,000 in place of 0.2 it takes out about 70% of the
occupations' leaning, and the scores hold. Which strength is best was read off these same tests.
