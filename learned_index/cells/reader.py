# @name A small network that reads an address
from numba import njit, prange

CELLS, WIDE, LETTERS, LONGEST = 16, 32, 128, 100
PARTS = 4
quick = njit(fastmath=True)


@quick
def squash(x, out, bits):
    """1 / (1 + exp(-x)) for a few numbers at once. bits is out, read as whole numbers."""
    for i in range(len(x)):
        y = min(max(-x[i], np.float32(-30)), np.float32(30)) * np.float32(1.4426950)
        whole = np.floor(y)
        rest = (y - whole) * np.float32(0.6931472)
        power = np.float32(1 / 720)
        for c in (1 / 120, 1 / 24, 1 / 6, 1 / 2, 1.0, 1.0):
            power = power * rest + np.float32(c)
        bits[i] = (np.int32(whole) + 127) << 23
        out[i] = np.float32(1) / (np.float32(1) + out[i] * power)


@quick
def read_one(text, start, end, inputs, U, tape):
    """A gated recurrent unit's walk over one address. The tape keeps all of its steps."""
    steps = min(end - start, LONGEST)
    a, g = np.empty(3 * CELLS, np.float32), np.empty(3 * CELLS, np.float32)
    bits = g.view(np.int32)
    tape[0, 0] = 0
    for t in range(steps):
        h = tape[t, 0]
        a[:] = inputs[text[start + t] & 127]
        for k in range(CELLS):
            for i in range(2 * CELLS):
                a[i] += U[k, i] * h[k]
        squash(a[: 2 * CELLS], g[: 2 * CELLS], bits[: 2 * CELLS])
        for k in range(CELLS):
            kept = g[CELLS + k] * h[k]
            for i in range(CELLS):
                a[2 * CELLS + i] += U[k, 2 * CELLS + i] * kept
        for i in range(2 * CELLS, 3 * CELLS):
            a[i] *= np.float32(2)
        squash(a[2 * CELLS :], g[2 * CELLS :], bits[2 * CELLS :])
        for i in range(CELLS):
            # tanh(x) from the same curve
            new = np.float32(2) * g[2 * CELLS + i] - np.float32(1)
            tape[t + 1, 0, i] = h[i] + g[i] * (new - h[i])
            tape[t + 1, 1, i], tape[t + 1, 2, i], tape[t + 1, 3, i] = g[i], g[CELLS + i], new
    return steps


@quick
def walk_back(text, start, steps, U, tape, d, to_inputs, to_U):
    """The slopes, from the last letter to the first."""
    one = np.float32(1)
    a = np.empty(3 * CELLS, np.float32)
    for t in range(steps, 0, -1):
        h, z, r, new = tape[t - 1, 0], tape[t, 1], tape[t, 2], tape[t, 3]
        for i in range(CELLS):
            a[2 * CELLS + i] = d[i] * z[i] * (one - new[i] * new[i])
            a[i] = d[i] * (new[i] - h[i]) * z[i] * (one - z[i])
        for k in range(CELLS):
            s = np.float32(0)
            for i in range(CELLS):
                s += U[k, 2 * CELLS + i] * a[2 * CELLS + i]
            a[CELLS + k] = s * h[k] * r[k] * (one - r[k])
            d[k] = d[k] * (one - z[k]) + s * r[k]
        for k in range(CELLS):
            s = np.float32(0)
            for i in range(2 * CELLS):
                s += U[k, i] * a[i]
                to_U[k, i] += a[i] * h[k]
            d[k] += s
            for i in range(CELLS):
                to_U[k, 2 * CELLS + i] += a[2 * CELLS + i] * h[k] * r[k]
        for i in range(3 * CELLS):
            to_inputs[text[start + t - 1] & 127, i] += a[i]


@njit(parallel=True, fastmath=True)
def batch(text, edges, bad, rows, inputs, U, v, c):
    to_inputs = np.zeros((PARTS, LETTERS, 3 * CELLS), np.float32)
    to_U = np.zeros((PARTS, CELLS, 3 * CELLS), np.float32)
    to_v = np.zeros((PARTS, CELLS + 1), np.float32)
    for p in prange(PARTS):
        tape = np.zeros((LONGEST + 1, 4, CELLS), np.float32)
        d = np.empty(CELLS, np.float32)
        for i in rows[p::PARTS]:
            steps = read_one(text, edges[i], edges[i + 1], inputs, U, tape)
            s = c
            for k in range(CELLS):
                s += v[k] * tape[steps, 0, k]
            off = np.float32(1) / (np.float32(1) + np.exp(-s)) - np.float32(bad[i])
            for k in range(CELLS):
                to_v[p, k] += off * tape[steps, 0, k]
                d[k] = off * v[k]
            to_v[p, CELLS] += off
            walk_back(text, edges[i], steps, U, tape, d, to_inputs[p], to_U[p])
    return to_inputs, to_U, to_v


@njit(parallel=True, fastmath=True)
def read_all(text, edges, inputs, U, v, c):
    out = np.empty(len(edges) - 1, np.float32)
    for p in prange(64):
        tape = np.zeros((LONGEST + 1, 4, CELLS), np.float32)
        for i in range(p, len(out), 64):
            steps = read_one(text, edges[i], edges[i + 1], inputs, U, tape)
            s = c
            for k in range(CELLS):
                s += v[k] * tape[steps, 0, k]
            out[i] = s
    return out


def as_text(addresses):
    """All addresses in one run of bytes, and where each begins."""
    raw = [address.encode() for address in addresses]
    return np.frombuffer(b"".join(raw), "u1"), np.cumsum([0] + [len(r) for r in raw])


def scores(parts, text, edges):
    """How much like phishing each address looks."""
    letters, W, b, U, v = parts
    return read_all(text, edges, letters @ W + b, U, v[:-1], v[-1])


def slopes(parts, text, edges, bad, rows):
    letters, W, b, U, v = parts
    to_inputs, to_U, to_v = batch(text, edges, bad, rows, letters @ W + b, U, v[:-1], v[-1])
    to_inputs = to_inputs.sum(axis=0)
    found = to_inputs @ W.T, letters.T @ to_inputs, to_inputs.sum(axis=0), to_U.sum(axis=0)
    return [g / len(rows) for g in (*found, to_v.sum(axis=0))]


def reader(bad_ones, good_ones, passes=5, size=512, rate=0.01, seed=0):
    """Train on both lists with Adam, in steps that get smaller."""
    rng = np.random.default_rng(seed)
    text, edges = as_text([*bad_ones, *good_ones])
    bad = np.arange(len(edges) - 1) < len(bad_ones)
    square = [np.linalg.qr(rng.normal(size=(CELLS, CELLS)))[0] for _ in range(3)]
    parts = [
        rng.normal(0, 0.1, (LETTERS, WIDE)),
        rng.normal(0, WIDE**-0.5, (WIDE, 3 * CELLS)),
        np.zeros(3 * CELLS),
        np.concatenate(square, axis=1),
        np.zeros(CELLS + 1),
    ]
    parts = [np.ascontiguousarray(p, "f4") for p in parts]
    mean, squares = [np.zeros_like(p) for p in parts], [np.zeros_like(p) for p in parts]
    steps = passes * (len(bad) // size)
    order = np.concatenate(
        [rng.permutation(len(bad))[: steps // passes * size] for _ in range(passes)]
    )
    for t in range(1, steps + 1):
        found = slopes(parts, text, edges, bad, order[(t - 1) * size : t * size])
        length = sum((g * g).sum() for g in found) ** 0.5
        for p, g, m, s in zip(parts, found, mean, squares, strict=True):
            g = g / max(1, length)
            m += 0.1 * (g - m)
            s += 0.001 * (g * g - s)
            step = m / (1 - 0.9**t) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)
            p -= rate * (1 - t / steps) * step
    return parts
