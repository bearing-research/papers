## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. What differs from the
paper, and what was settled later:

- None of its data is public. Ours are 5 to 50 million keys, where the paper has 190 to 200 million,
  so more of a B-tree fits in the processor's own memory here. With 50 times as many keys, the gain
  did not grow.
- The code is Python compiled with Numba, not the paper's C++, and the same search is in every
  index. The time is the better of two ways to search.
- One lookup at a time is what our list says, and what the first claim is judged by. If lookups
  overlap, two sets of three pass, not one. The verdict is the same.
- Timings wander, by up to a fifth from one run to the next. On the edit times an earlier run had
  the learned index ahead by 1.2, this one has it behind.
- Our log-normal keys are spread over 2 to the power of 50, so that 50 million of them differ. The
  paper scales its own to a billion. Hashing was first tried on ours alone, where the model gains
  nothing. The paper's recipe was added after that, and it turns the verdict from *does not hold* to
  *in part*.
- The addresses are another list than the paper's, from Google, and may be easier to tell apart.
