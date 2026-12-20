"""Works out which character each ID in the API stands for, and saves characters.json.

The API gives numbers and the site's player pages give names, so this finds the same
matches in both and reads the names off.
"""
import collections, gzip, json, re, time, urllib.request
from collect import get


def page(player):
    request = urllib.request.Request("https://wank.wavu.wiki/player/" + player, headers={"Accept-Encoding": "gzip", "User-Agent": "tekken-analysis/1.0"})
    with urllib.request.urlopen(request, timeout=60) as r:
        body = r.read()
    return (gzip.decompress(body) if r.headers.get("Content-Encoding") == "gzip" else body).decode()


matches = get()
by_pair, games = collections.defaultdict(list), collections.defaultdict(list)
for m in matches:
    a, b = m["p1_polaris_id"], m["p2_polaris_id"]
    by_pair[a, b].append((m["p1_chara_id"], m["p2_chara_id"])); by_pair[b, a].append((m["p2_chara_id"], m["p1_chara_id"]))
    games[a].append(m["p1_chara_id"]); games[b].append(m["p2_chara_id"])

votes, seen = collections.defaultdict(collections.Counter), set()
while True:
    # open the page that would show us the most characters we have few votes for
    need = {c for g in games.values() for c in g if sum(votes[c].values()) < 5}
    worth = lambda p: len({c for (a, _), chars in by_pair.items() if a == p for pair in chars for c in pair} & need)
    best = max((p for p in games if p not in seen), key=worth)
    if not need or not worth(best) or len(seen) > 45: break
    seen.add(best)
    for row in re.findall(r"<tr>.*?</tr>", page(best), re.S):
        names, players = re.findall(r'<span class="char">(.*?)</span>', row), re.findall(r"/player/(\w+)", row)
        ids = set(by_pair.get(tuple(players), []))
        if len(names) == 2 and len(ids) == 1:  # skip pairs who changed characters between games
            for i, name in zip(ids.pop(), names): votes[i][name.replace("\u200b", "")] += 1
    time.sleep(1)

# Players who switch characters leave a few wrong votes, so hand out the surest names first, each once.
names = {}
for i, name, n in sorted(((i, name, n) for i, v in votes.items() for name, n in v.items()), key=lambda x: -x[2]):
    if i not in names and name not in names.values(): names[i] = name
assert len(names) == len(votes), "a character has no name"
json.dump({i: names[i] for i in sorted(names)}, open("characters.json", "w"), indent=1)
print(len(votes), "characters from", len(seen), "pages")
