## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Some things were
settled later, or need a word:

- The paper does not say how large its steps are on the two small problems. Five sizes are tried,
  and each rule gets the one with the lowest average regret, on each problem by itself. Adam fails
  with all five. AMSGrad is at the best point in all ten runs by chance with only one of them, 1,
  and the others leave it short.
- By chance, AMSGrad has to end below -0.8 and AdamNC below -0.9. The first mark was read off the
  paper's own curve, before any run. AdamNC, which has no such curve, got the stricter one. Two of
  its ten runs miss it, one by a hair and one at -0.80.
- It does not say for how long its networks learn either. Here it is 5,000 steps on digits, and
  6,000 on photos.
- The paper's network for photos has wider layers, and would take a day here. Ours is smaller, so
  its result is listed beyond the paper's setup.

Its theorems are proofs, and are not tested here. A cell that says *not tested* is one where there
was nothing simple to add.
