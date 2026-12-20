"""Collects a random sample of Tekken 8 ranked matches from the public Wavu Wank API.

    python collect.py

The API returns 700 seconds of matches per request. This takes random 700-second windows
from the last 28 days, one request at a time, and keeps no player names or IDs: each player
becomes a random number that only means something inside this file.
"""
import gzip, json, random, time, urllib.request
import pandas as pd

WINDOWS, DAYS, API = 160, 28, "https://wank.wavu.wiki/api/replays"
KEEP = ["battle_at", "battle_type", "game_version", "stage_id", "winner"] + [
    f"p{p}_{k}" for p in (1, 2) for k in ("user_id", "chara_id", "rank", "power", "rating_before", "region_id", "rounds")]


def get(before=None):
    request = urllib.request.Request(API + (f"?before={before}" if before else ""),
                                     headers={"Accept-Encoding": "gzip", "User-Agent": "tekken-analysis/1.0"})
    for wait in (5, 20, 60, None):
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                body = r.read()
                return json.loads(gzip.decompress(body) if r.headers.get("Content-Encoding") == "gzip" else body)
        except (OSError, ValueError):
            if wait is None: raise
            time.sleep(wait)


if __name__ == "__main__":
    latest = get()[0]["battle_at"]
    slots = random.Random(8).sample(range(DAYS * 86400 // 700), WINDOWS)
    frames = []
    for n, slot in enumerate(slots, 1):
        rows = get(latest - slot * 700)
        if rows: frames.append(pd.DataFrame(rows)[KEEP])  # empty while the game's servers are down
        print(n, len(rows), flush=True)
        time.sleep(1)
    df = pd.concat(frames, ignore_index=True)
    ids = pd.unique(df[["p1_user_id", "p2_user_id"]].values.ravel())
    number = dict(zip(random.Random().sample(list(ids), len(ids)), range(len(ids))))
    for p in (1, 2): df[f"p{p}_player"] = df.pop(f"p{p}_user_id").map(number)
    df.to_parquet("matches.parquet", index=False)
    print("saved", len(df), "matches,", len(ids), "players")
