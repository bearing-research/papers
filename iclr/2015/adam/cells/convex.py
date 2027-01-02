# @name A convex problem that Adam gets wrong
def play(rule, steps, size, seen=(), **settings):
    """Reddi, Kale and Kumar's problem. The cost of a number x from -1 to 1 is 1010 x one time
    in 101, and -10 x the other times. Added up it falls to the left, so -1 is best. Returns
    x, and how much more than at -1 was paid per step so far, at the counts in `seen`."""
    x, memory, regret, out = 0.0, [0.0, 0.0, 0.0], 0.0, []
    for t in range(1, steps + 1):
        slope = 1010.0 if t % 101 == 1 else -10.0
        regret += slope * (x + 1)
        x = min(1.0, max(-1.0, x - rule(slope, memory, size / t**0.5, t, **settings)))
        if t in seen:
            out.append((t, x, regret / t))
    return out


def adam_number(g, memory, size, t, beta1=0.9, beta2=0.999, never_forget=False):
    """Adam's step for one number. `never_forget` is Reddi and others' AMSGrad: divide by the
    largest mean of squares so far."""
    memory[0] += (1 - beta1) * (g - memory[0])
    memory[1] += (1 - beta2) * (g * g - memory[1])
    if never_forget:
        memory[2] = max(memory[2], memory[1])
        return size * memory[0] / (memory[2] ** 0.5 + 1e-8)
    corrected = memory[1] / (1 - beta2**t)
    return size * memory[0] / (1 - beta1**t) / (corrected**0.5 + 1e-8)


def adagrad_number(g, memory, size, t):
    memory[0] += g * g
    return size * t**0.5 * g / (memory[0] ** 0.5 + 1e-8)  # it shrinks its steps by itself


COUNTS = tuple(int(10 ** (n / 4)) for n in range(8, 25))  # up to 1,000,000
PLAYERS = {
    "Adam, beta2 0.99": (adam_number, {"beta2": 0.99}),
    "Adam, as usual": (adam_number, {}),
    "AMSGrad": (adam_number, {"never_forget": True}),
    "AdaGrad": (adagrad_number, {}),
}
convex = pd.DataFrame(
    [
        {"method": name, "step size": size, "steps": t, "x": x, "paid too much per step": r}
        for name, (rule, settings) in PLAYERS.items()
        for size in (0.1, 1.0)
        for t, x, r in play(rule, COUNTS[-1], size, COUNTS, **settings)
    ]
)
convex[convex["steps"] == COUNTS[-1]].round(3).reset_index(drop=True)
