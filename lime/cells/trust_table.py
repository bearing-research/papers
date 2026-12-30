# @name Trust, next to the paper
PAPER_F1 = {  # its table 1
    "random": [14.6, 14.8, 14.7, 14.7, 14.2, 14.3, 14.5, 14.4],
    "parzen": [84.0, 87.6, 94.3, 92.3, 87.0, 81.7, 94.2, 87.3],
    "greedy": [53.7, 47.4, 45.0, 53.3, 52.4, 58.1, 46.6, 55.1],
    "LIME": [96.6, 94.5, 96.2, 96.7, 96.6, 91.8, 96.1, 95.6],
}
f1 = trust.pivot_table(index="user", columns=["reviews of", "model"], values="F1", sort=False)
f1 = f1[[(name, kind) for name in ("books", "DVDs") for kind in KINDS]]
paper_f1 = pd.DataFrame(PAPER_F1, index=f1.columns).T
trust_table = pd.concat({"here": f1, "the paper": paper_f1}, names=["", "user"]).round(1)
trust_table.columns = [f"{name}, {kind}" for name, kind in trust_table.columns]
trust_table.reset_index()
