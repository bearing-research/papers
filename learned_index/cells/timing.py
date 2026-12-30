# @name How a lookup is timed
import platform
import time

ASKED = 500_000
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
            kind = ir.FunctionType(nothing, [number])
            fence = builder.module.declare_intrinsic("llvm.aarch64.isb", (), kind)
            builder.call(fence, [number(15)])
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


def nanoseconds(find, index, keys, seed, apart, searches=(jumping, steady), times=5):
    """A lookup's time with the better way to search, and the shortest of five tries.

    Left alone, the processor starts on the next lookups before it has the answer to this one. With
    apart, each lookup has to wait for the last.
    """
    places = np.random.default_rng(seed).integers(0, len(keys), ASKED)
    asked = keys[places]
    taken = []
    for search in searches:
        visit(find, index, keys, search, asked[:100], places[:100], apart)
        for _ in range(times):
            start = time.perf_counter()
            wrong = visit(find, index, keys, search, asked, places, apart)
            taken.append((time.perf_counter() - start) / ASKED * 1e9)
            if wrong:
                raise ValueError(f"{wrong} of {ASKED} keys were not found where they are")
    return min(taken)


def fresh(keys):
    """A copy for which the system uses large memory pages, as it may not for loaded values."""
    return np.array(keys)
