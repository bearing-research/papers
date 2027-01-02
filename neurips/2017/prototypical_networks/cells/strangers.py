# @name With and without the alphabets of the test
# @timeout 7200
STRANGERS = {
    "no strange alphabet": (PROTO, without),
    "other characters of theirs too": (PROTO, with_some),
}
strangers_met = teach_all(STRANGERS)
LESSONS = RIVALS | CHOICES | STRANGERS
taught = rivals | choices | strangers_met
print(f"{len(taught)} networks in all")
