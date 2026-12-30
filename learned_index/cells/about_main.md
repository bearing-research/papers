## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. What differs from the
paper, and what was settled later:

- None of its data is public. Ours are 5 to 50 million keys, where the paper has 190 to 200 million,
  so more of a B-tree fits in the processor's own memory here. With 50 times as many keys, the gain
  did not grow.
- The code is Python compiled with Numba, not the paper's C++, and the same search is in every
  index. The time is the better of two ways to search.
- One lookup at a time is what our list says, and what the first claim is judged by. If lookups
  overlap, the gain is larger, but still one set of three passes.
- Timings wander. So all indexes are timed in turn, in five rounds, and the median counts. One at a
  time, the learned index still lost a round to the B-tree on longitudes and on edit times.
- A review after the first results changed how things are measured, not the marks. The timing in
  rounds came from it. The hybrid's small B-trees now have the page size that is best for the set.
  Before, the hybrid took 1.3 times as long as the B-tree on edit times, and that claim did not
  hold. The size is now next to the smallest B-tree within 5% of the fastest, not the fastest: it
  was 21 and 52 times smaller, and is 11 and 13. The verdict on size is the same.
- Our log-normal keys are spread over 2 to the power of 50, so that 50 million of them differ. The
  paper scales its own to a billion. Hashing was first tried on ours alone, where the model gains
  nothing. The paper's recipe was added after that, and it turns the verdict from *does not hold* to
  *in part*.
- The addresses are another list than the paper's, from Google, and may be easier to tell apart.
