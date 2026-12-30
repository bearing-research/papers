# @name Two ways to search, and a B-tree
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic

# Every lookup becomes one piece of code, whatever the index. Otherwise the time depends on how the
# compiler happens to pass numbers between functions, and on Numba's counting of who uses an array:
# both can keep the processor from loading the next keys ahead of time.
fast = njit(_nrt=False, forceinline=True)


@intrinsic
def likely(typingctx, x):
    """Keep this a jump: the compiler turns it into arithmetic in some indexes and not in others."""

    def make(context, builder, sig, args):
        bit = ir.IntType(1)
        kind = ir.FunctionType(bit, [bit, bit])
        expect = builder.module.declare_intrinsic("llvm.expect", [bit], kind)
        return builder.call(expect, [args[0], bit(1)])

    return types.boolean(types.boolean), make


@fast
def jumping(keys, low, high, key):
    """The first place in a range whose key is not below this one. The processor guesses ahead."""
    while low < high:
        middle = (low + high) >> 1
        if likely(keys[middle] < key):
            low = middle + 1
        else:
            high = middle
    return low


@fast
def steady(keys, low, high, key):
    """The same with no jump to guess wrong, but each step waits for the one before."""
    left = high - low
    while left > 1:
        half = left >> 1
        low += (keys[low + half - 1] < key) * half
        left -= half
    return low + (left == 1 and keys[low] < key)


def b_tree(keys, page):
    """Every page-th key, every page-th of those, and so on, up to one page."""
    levels = [keys]
    while len(levels[0]) > page:
        levels.insert(0, levels[0][::page].copy())
    starts = np.cumsum([0] + [len(level) for level in levels[:-1]])
    return page, np.concatenate(levels[:-1] or [keys[:0]]), starts


@fast
def in_tree(tree, keys, key, search):
    page, inner, starts = tree
    at = 0
    for level in range(len(starts) - 1):
        first, last = starts[level], starts[level + 1]
        low = first + at * page
        at = search(inner, low, min(low + page, last), key + 1) - first - 1
    # A key below all others would go left of the first page.
    low = max(at, 0) * page
    return search(keys, low, min(low + page, len(keys)), key)


def plain_table(keys, bits):
    """Where the keys with each run of leading bits begin."""
    shift = max(int(keys[-1]).bit_length() - bits, 0)
    parts = np.arange((int(keys[-1]) >> shift) + 2) << shift
    return shift, np.searchsorted(keys, parts).astype("i4")


@fast
def in_table(table, keys, key, search):
    shift, starts = table
    part = max(key, 0) >> shift
    if part + 1 >= len(starts):
        return len(keys)
    return search(keys, starts[part], starts[part + 1], key)


def megabytes(index):
    return sum(part.nbytes for part in index if isinstance(part, np.ndarray)) / 1e6
