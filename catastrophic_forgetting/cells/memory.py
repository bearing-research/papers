# @name What each way has to remember
memory = pd.DataFrame(
    [
        ("EWC", "two numbers for each weight", SPRING_BYTES, after("EWC", MANY)),
        *(
            (f"{kept:,} pictures of each task", "the pictures", MANY * kept * PICTURE_BYTES, right)
            for kept, right in (
                (100, after("100 stored", MANY)),
                (SAME_MEMORY, after("same memory stored", MANY)),
                (2000, after("2,000 stored", MANY)),
            )
        ),
    ],
    columns=["way", "keeps", "bytes", f"right after {MANY} tasks"],
)
memory.assign(megabytes=memory["bytes"] / 1e6).drop(columns="bytes").round(1)
