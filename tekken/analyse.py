"""Finds out what decides a Tekken 8 ranked match, and writes data.json for the page.

    python analyse.py
"""
import json
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

names = {int(k): v for k, v in json.load(open("characters.json")).items()}
ids = sorted(names); n_chars = len(ids); index = {c: i for i, c in enumerate(ids)}
TIERS = [("Beginner to Eliminator", 0, 14), ("Garyu to Battle Ruler", 15, 20), ("Fujin to Bushin", 21, 24),
         ("Tekken King to God of Destruction I", 25, 29), ("God of Destruction II and up", 30, 37)]

d = pd.read_parquet("matches.parquet").sort_values("battle_at", kind="stable").reset_index(drop=True)
total, players = len(d), int(pd.unique(d[["p1_player", "p2_player"]].values.ravel()).size)
d = d[(d.winner != 3) & (d.p1_rounds != d.p2_rounds)].reset_index(drop=True)  # draws
y = (d.winner == 1).to_numpy().astype(int)
a, b = d.p1_chara_id.map(index).to_numpy(), d.p2_chara_id.map(index).to_numpy()
gap = (d.p1_rating_before - d.p2_rating_before).to_numpy() / 100
rank_gap = (d.p1_rank - d.p2_rank).to_numpy().astype(float)
tier = ((d.p1_rank + d.p2_rank) / 2).round().astype(int).to_numpy()
assert ((d.winner == 1) == (d.p1_rounds > d.p2_rounds)).all()


def features(kind, rows):
    """Every column flips sign when the players swap sides, so neither side gets an edge."""
    g, r = gap[rows], rank_gap[rows]
    skill = np.column_stack([g, np.sign(g) * np.minimum(abs(g), 10) ** 1.5])  # the second bends the curve for big gaps
    if kind == "rating": return skill
    skill = np.column_stack([skill, r, g * 0 + r * np.abs(r) / 10])
    if kind == "skill": return skill
    m, k = len(g), np.arange(len(g))
    chars = sparse.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[k, k], np.r_[a[rows], b[rows]])), (m, n_chars))
    return sparse.hstack([sparse.csr_matrix(skill), chars]).tocsr()


def fit(kind, rows):
    return LogisticRegression(C=10, max_iter=400, fit_intercept=False).fit(features(kind, rows), y[rows])


def matchups(p, rows):
    """How much each pairing differs from what rating and character predict, on the logit scale.

    Pairings with few matches are pulled towards zero in proportion to their noise."""
    lo, hi, flip = np.minimum(a[rows], b[rows]), np.maximum(a[rows], b[rows]), np.where(a[rows] < b[rows], 1, -1)
    keep = lo != hi; pair = lo * n_chars + hi
    miss = np.bincount(pair[keep], ((y[rows] - p) * flip)[keep], n_chars ** 2)
    info = np.bincount(pair[keep], (p * (1 - p))[keep], n_chars ** 2)
    raw = np.divide(miss, info, out=np.zeros_like(miss), where=info > 0); used = info > 0
    spread = max(0, (np.sum(info[used] * raw[used] ** 2) - used.sum()) / np.sum(info[used]))  # real variance left after noise
    shrunk = raw * spread / (spread + np.divide(1, info, out=np.full_like(info, 1e9), where=used))
    table = shrunk.reshape(n_chars, n_chars); count = np.bincount(pair[keep], minlength=n_chars ** 2).reshape(n_chars, n_chars)
    return table - table.T, count + count.T, spread, raw.reshape(n_chars, n_chars), info.reshape(n_chars, n_chars)


logit = lambda p: np.log(p / (1 - p)); expit = lambda z: 1 / (1 + np.exp(-z))

# 1. How well can a match be called? Learn from the earlier 80%, test on the latest 20%.
cut = int(len(d) * .8); train, test = np.arange(cut), np.arange(cut, len(d)); scores = {}
def score(name, p): scores[name] = [round(float(accuracy_score(y[test], p > .5)), 4), round(float(log_loss(y[test], p)), 4)]
score("Coin flip", np.full(len(test), .5))
for kind, label in (("rating", "Rating only"), ("skill", "Rating and rank"), ("chars", "Plus characters")):
    model = fit(kind, train); p = model.predict_proba(features(kind, test))[:, 1]; score(label, p)
table = matchups(model.predict_proba(features("chars", train))[:, 1], train)[0]
score("Plus matchups", expit(logit(p) + table[a[test], b[test]]))
X = np.column_stack([gap, rank_gap, d.p1_rating_before, d.p2_rating_before, d.p1_rank, d.p2_rank, a, b])
boost = HistGradientBoostingClassifier(max_iter=150, learning_rate=.08, categorical_features=[6, 7], random_state=0).fit(X[train], y[train])
score("Gradient boosting, everything", boost.predict_proba(X[test])[:, 1])
for k, v in scores.items(): print(f"{k:32}{v}")

# 2. Are matchups real? Estimate them separately in the two halves and see if they agree.
def half(rows):
    m = fit("chars", rows); return matchups(m.predict_proba(features("chars", rows))[:, 1], rows)
order = np.random.default_rng(0).permutation(len(d)); h1, h2 = half(order[::2]), half(order[1::2])
u = np.triu_indices(n_chars, 1); busy = np.minimum(h1[4][u], h2[4][u]) >= 50
agree = float(np.corrcoef(h1[3][u][busy], h2[3][u][busy])[0, 1]); print("two halves agree, r =", round(agree, 3), "on", busy.sum(), "pairings")

# 3. Numbers for the page, from all matches.
everything = np.arange(len(d)); model = fit("chars", everything); coef = model.coef_[0]
expected = model.predict_proba(features("chars", everything))[:, 1]
delta, count, spread, raw, info = matchups(expected, everything)
strength = coef[4:] - coef[4:].mean()
even = expit(strength[:, None] - strength[None, :] + delta)
real = np.abs(raw[u]) * np.sqrt(info[u]); from scipy.stats import norm
pv = np.sort(2 * norm.sf(real)); keep = np.nonzero(pv <= .05 * np.arange(1, len(pv) + 1) / len(pv))[0]
clear = int(keep[-1] + 1) if len(keep) else 0
print("matchup spread", round(float(np.sqrt(spread)), 3), "logit; clear pairings", clear, "of", len(pv))

# Does it change at the top? Same estimate, high-ranked matches only, judged on the latest 20% of them.
high = np.nonzero(tier >= 30)[0]; early, late = high[:int(len(high) * .8)], high[int(len(high) * .8):]
m = fit("chars", early); t = matchups(m.predict_proba(features("chars", early))[:, 1], early); p = m.predict_proba(features("chars", late))[:, 1]
base = fit("skill", early).predict_proba(features("skill", late))[:, 1]
top = {"skill": round(float(accuracy_score(y[late], base > .5)) * 100, 1), "matchups": round(float(accuracy_score(y[late], expit(logit(p) + t[0][a[late], b[late]]) > .5)) * 100, 1), "matches": len(high)}
print("high ranks", top, "spread", round(float(np.sqrt(t[2])), 3))

long = pd.concat([pd.DataFrame({"c": a, "o": b, "w": y, "t": tier, "player": d.p1_player}), pd.DataFrame({"c": b, "o": a, "w": 1 - y, "t": tier, "player": d.p2_player})])
def win_rate(x):
    """Share won with a 95% margin. The margin treats each player as one unit, since one person's matches go together."""
    x = x[x.c != x.o]; m = x.w.mean(); n = len(x)
    e = (x.w - m).groupby(x.player).sum(); return [round(m * 100, 1), round(196 * float(np.sqrt((e ** 2).sum())) / n, 1), n]
rates = {}
for c, x in long.groupby("c"):
    rates[c] = {"all": win_rate(x), "tiers": [win_rate(x[x.t.between(lo, hi)]) for _, lo, hi in TIERS]}
sizes = [int(((long.t >= lo) & (long.t <= hi)).sum()) for _, lo, hi in TIERS]
picks = {c: [round(100 * ((x.t >= lo) & (x.t <= hi)).sum() / s, 2) for (_, lo, hi), s in zip(TIERS, sizes)] for c, x in long.groupby("c")}

edges = [0, .25, .5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8]; stronger = np.where(gap >= 0, y, 1 - y); curve = []
for lo, hi in zip(edges, edges[1:]):
    m = (abs(gap) >= lo) & (abs(gap) < hi) & (gap != 0); curve.append([round(float(abs(gap[m]).mean() * 100)), round(float(stronger[m].mean() * 100), 1), int(m.sum())])
margin = np.abs(d.p1_rounds - d.p2_rounds).value_counts(normalize=True)
side = [round(float(y.mean() * 100), 2), round(float(196 * np.sqrt(.25 / len(y))), 2)]
out = {
    "matches": total, "players": players,
    "from": str(pd.to_datetime(d.battle_at.min(), unit="s").date()), "to": str(pd.to_datetime(d.battle_at.max(), unit="s").date()),
    "chars": [names[c] for c in ids], "tiers": [t[0] for t in TIERS], "tierSizes": [s // 2 for s in sizes],
    "rates": [rates[i]["all"] for i in range(n_chars)], "tierRates": [rates[i]["tiers"] for i in range(n_chars)], "picks": [picks[i] for i in range(n_chars)],
    "even": (even * 100).round(1).tolist(), "count": count.tolist(), "skill": [round(float(x), 5) for x in fit("rating", everything).coef_[0]], "top": top,
    "detect": round(float(np.median(norm.isf(.025 / len(pv)) / np.sqrt(info[u]) / 4)) * 100),  # points, for the first pairing to pass the test
    "swing": round(float(np.sqrt(spread)) / 4 * 100, 1),
    "curve": curve, "scores": scores, "agree": round(agree, 2), "clear": clear, "pairs": len(pv),
    "side": side, "rounds": {f"3-{3 - k}": round(float(margin[k] * 100), 1) for k in (3, 2, 1)},
}
assert np.allclose(even + even.T, 1) and abs(margin.sum() - 1) < 1e-9 and sum(rates[i]["all"][2] for i in range(n_chars)) % 2 == 0
json.dump(out, open("data.json", "w"), separators=(",", ":"))
