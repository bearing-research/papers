# @name Five new characters at a time
# @timeout 7200
from time import perf_counter

# Four tasks in a round, not 32: a round is then more than ten times as fast. With five drawings to
# learn from and convolutions it is still slow, and has fewer rounds.
ROUNDS = {"convolutions": 60_000, "plain": 40_000}
FEWER = 8_000
LESSONS = {
    f"{layers}, {shown} shown": Lesson(
        shown=shown, asked=shown, layers=layers, rounds=ROUNDS[layers]
    )
    for layers in ROUNDS
    for shown in (1, 5)
}
once = "convolutions, 1 shown"
LESSONS["convolutions, 5 shown"] = LESSONS["convolutions, 5 shown"]._replace(rounds=FEWER)
LESSONS[f"{once}, no second derivatives"] = LESSONS[once]._replace(second=False)
old, new = jnp.asarray(taught_on), jnp.asarray(kept_back)
readers, seconds, named = {}, {}, {}
for name, lesson in LESSONS.items():
    began = perf_counter()
    readers[name] = jax.block_until_ready(teach_reader(START, old, lesson))
    # With the few seconds that it takes to translate the code for the processor.
    seconds[name] = (perf_counter() - began) / lesson.rounds
    named[name] = np.asarray(right(readers[name], new, lesson))
    named[f"{name}, only the last layer learns"] = np.asarray(
        right(readers[name], new, lesson._replace(last_only=True))
    )
reading = pd.DataFrame(
    {
        "named right, %": {name: some.mean() for name, some in named.items()},
        "give or take": {n: 1.96 * some.std() / len(some) ** 0.5 for n, some in named.items()},
        "ms a round": {name: 1000 * spent for name, spent in seconds.items()},
    }
).rename_axis("start")
reading.reset_index().round(2)
