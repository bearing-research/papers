# @name The paper's way, and matching networks
# @timeout 7200
from concurrent.futures import ThreadPoolExecutor


def teach_all(lessons):
    """Four networks at a time, one on each core."""
    with ThreadPoolExecutor(4) as pool:
        found = pool.map(lambda one: teach(*one), lessons.values())
        return dict(zip(lessons, found, strict=True))


PROTO = Lesson()
MATCH = Lesson(nearness="cosine", average=False)
RIVALS = {
    "prototypes, 1 shown": (PROTO, taught_on),
    "prototypes, 5 shown": (PROTO._replace(shown=5), taught_on),
    "matching, 1 shown": (MATCH, taught_on),
    "matching, 5 shown": (MATCH._replace(shown=5), taught_on),
}
rivals = teach_all(RIVALS)
print(f"{len(rivals)} networks taught")
