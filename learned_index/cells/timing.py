# @name How a lookup is timed
import platform
import time

ASKED = 500_000
ROUNDS = 5
INTEL = platform.machine() in ("x86_64", "AMD64")


@intrinsic
def wait(typingctx):
    """Let everything before this finish first."""

    def make(context, builder, sig, args):
        nothing, number = ir.VoidType(), ir.IntType(32)
        if INTEL:
            kind = ir.FunctionType(nothing, [])
            builder.call(builder.module.declare_intrinsic("llvm.x86.sse2.lfence", (), kind), [])
        else:
            # On ARM one of them waits for memory, the other for the instructions.
            kind = ir.FunctionType(nothing, [number])
            for name in ("llvm.aarch64.dsb", "llvm.aarch64.isb"):
                builder.call(builder.module.declare_intrinsic(name, (), kind), [number(15)])
        return context.get_dummy_value()

    return types.void(), make


@njit(_nrt=False)
def visit(find, index, keys, search, asked, places, apart):
    """Look up one key after another, and count the wrong answers."""
    wrong = 0
    for i in range(len(asked)):
        if apart:
            wait()
        wrong += find(index, keys, asked[i], search) != places[i]
    return wrong


def nanoseconds(find, index, keys, seed, apart, searches=(jumping, steady)):
    """A lookup's time with the better way to search.

    Left alone, the processor starts on the next lookups before it has the answer to this one. With
    apart, each lookup has to wait for the last.
    """
    places = np.random.default_rng(seed).integers(0, len(keys), ASKED)
    asked = keys[places]
    taken = []
    for search in searches:
        visit(find, index, keys, search, asked[:100], places[:100], apart)
        start = time.perf_counter()
        wrong = visit(find, index, keys, search, asked, places, apart)
        taken.append((time.perf_counter() - start) / ASKED * 1e9)
        if wrong:
            raise ValueError(f"{wrong} of {ASKED} keys were not found where they are")
    return min(taken)


def side_by_side(finders, keys, seed, apart, rounds=ROUNDS):
    """The time of each of these indexes, a row for each round.

    A computer is faster in one minute than in the next, so all of them take their turn in every
    round. Each round has its own copy of the keys, since it matters where in memory they lie.
    """
    timed = []
    for _ in range(rounds):
        copy = np.array(keys)
        timed.append(
            {
                name: nanoseconds(find, index, copy, seed, apart)
                for name, (find, index) in finders.items()
            }
        )
    return pd.DataFrame(timed)
