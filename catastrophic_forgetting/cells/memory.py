# @name What each way has to remember
PICTURE_BYTES = 784 + 1  # a pixel is one byte, and so is the label
memory = pd.DataFrame(
    [
        ("EWC", "two numbers for each weight", SPRING_BYTES, after("EWC", 10)),
        *(
            (f"{kept:,} pictures of each task", "the pictures", 10 * kept * PICTURE_BYTES, right)
            for kept, right in (
                (100, after("100 stored", 10)),
                (SAME_MEMORY, after("same memory stored", 10)),
                (2000, after("2,000 stored", 10)),
            )
        ),
    ],
    columns=["way", "keeps", "bytes", "right after ten tasks"],
)
memory.assign(megabytes=memory["bytes"] / 1e6).drop(columns="bytes").round(1)
