# @name Train it
# @timeout 3600
# Of the harmless addresses it learns from three fifths. One fifth sets the bar for the score, and
# one fifth is kept for the test.
fifth = len(harmless) // 5
to_set, to_test, to_learn = harmless[:fifth], harmless[fifth : 2 * fifth], harmless[2 * fifth :]
network_parts = reader(phishing, to_learn)
MODEL_BITS = 32 * sum(p.size for p in network_parts)
pd.DataFrame([{"numbers in it": MODEL_BITS // 32, "MB": MODEL_BITS / 8e6}])
