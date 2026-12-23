"""Numbers behind the Self-scout page: what each offense gives away before the snap.

Writes out/self_scout.json with every charted play packed into seven characters, plus five seasons of team results.
Also prints the checks quoted on the page. Usage: python analysis/self_scout.py
"""
import json

import numpy as np
import pandas as pd

from build_numbers import OUT, SEASON, fetch, plays

SEASONS = range(2022, SEASON + 1)
B62 = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
KEEP = ["season", "week", "posteam", "down", "pass", "epa", "success", "yards_gained", "run_location", "starting_hash",
        "receiver_player_id", "rusher_player_id", "is_motion", "under", "sit", "look"]


def situation(down, togo):
    """0 1st, 1-3 2nd short/medium/long, 4-6 3rd or 4th short/medium/long."""
    if down == 1:
        return 0
    if down == 2:
        return 1 if togo <= 3 else 2 if togo <= 7 else 3
    return 4 if togo <= 2 else 5 if togo <= 6 else 6


def load(year):
    d = plays(year)
    d = d[d.qb_location.isin(["U", "S", "P"]) & (d.is_qb_sneak != 1) & d.wp.between(.1, .9) & (d.half_seconds_remaining > 120)]
    d = d.assign(season=year, sit=[situation(*x) for x in zip(d.down, d.ydstogo)])
    return d[KEEP + ["n_offense_backfield"]]


def team_rate(d, keys, prior, k):
    """Pass rate in the same spot from the team's OTHER weeks, pulled toward the prior when there are few plays."""
    g, h = (d.groupby(["season", "posteam", *x, *keys])["pass"] for x in ([], ["week"]))
    return (g.transform("sum") - h.transform("sum") + k * prior) / (g.transform("size") - h.transform("size") + k)


def league_rate(d, keys):
    g, h = d.groupby(["season", *keys])["pass"], d.groupby(["season", "posteam", *keys])["pass"]
    return (g.transform("sum") - h.transform("sum") + .5) / (g.transform("size") - h.transform("size") + 1)


def add_guesses(d):
    """Would someone who knew the team's other games have guessed run or pass right?"""
    d["ps"] = team_rate(d, ["sit"], league_rate(d, ["sit"]), 40)
    d["p"] = team_rate(d, ["sit", "look"], league_rate(d, ["sit", "look"]), 20)
    d["ok0"], d["ok"] = (((d[c] >= .5) == (d["pass"] == 1)) * 1 for c in ("ps", "p"))
    return d


def tells(q):
    """Looks where a team leaned one way more than the league. Same rule as the page: 15+ plays."""
    g = q.groupby(["season", "posteam", "sit", "look"])["pass"].agg(x="sum", n="size").reset_index()
    t = g.groupby(["season", "sit", "look"])[["x", "n"]].transform("sum")
    p, lp = g.x / g.n, (t.x - g.x) / (t.n - g.n)
    g["side"], g["lp"] = p >= .5, lp
    g["a"], g["b"] = np.where(g.side, p, 1 - p), np.where(g.side, lp, 1 - lp)
    z, s = 1.645, g.n
    g["low"] = (g.a + z * z / 2 / s - z * np.sqrt(g.a * (1 - g.a) / s + z * z / 4 / s / s)) / (1 + z * z / s)
    g["z"] = (g.a - g.b) / np.sqrt(g.b * (1 - g.b) / s)
    return g


def checks(d):
    e = d[d.down < 3]
    print("early downs guessed right:", round(e[e.season == SEASON].ok.mean(), 3), "from down and distance alone:",
          round(e[e.season == SEASON].ok0.mean(), 3))
    t = e.groupby(["season", "posteam"]).agg(ok=("ok", "mean"), epa=("epa", "mean"))
    print("160 offenses, guessed right vs EPA per play: r =", round(t.ok.corr(t.epa), 2))
    d = d.assign(expected=np.where(d["pass"] == 1, d.p, 1 - d.p))
    for c, name in ((1, "pass"), (0, "run")):
        q = d[d["pass"] == c]
        cell, team = [q.season, q.sit], [q.season, q.posteam]
        x, y = (v - v.groupby(cell).transform("mean") for v in (q.expected, q.epa))
        x, y = (v - v.groupby(team).transform("mean") for v in (x, y))
        print(name, "EPA change per 10 points more expected:", round((x * y).sum() / (x * x).sum() / 10, 4))
    a, b = tells(d[d.week <= 9]), tells(d[d.week > 9])
    a = a[(a.n >= 10) & (a.a >= .7) & (a.low >= .6) & (a.z >= 1) & (a.b < .88)]
    m = a.merge(b[["season", "posteam", "sit", "look", "x", "n", "lp"]], on=["season", "posteam", "sit", "look"], suffixes=("", "2"))
    later = np.where(m.side, m.x2, m.n2 - m.x2).sum() / m.n2.sum()
    print(f"{len(m)} looks: {np.average(m.a, weights=m.n):.3f} through week 9, {later:.3f} after,",
          "league after", round(np.where(m.side, m.lp2, 1 - m.lp2) @ m.n2 / m.n2.sum(), 3))
    print(t.ok.loc[SEASON].sub(t.ok.loc[SEASON].mean()).abs().nsmallest(3))
    return t


def pack(d):
    name = fetch("players/players.csv").drop_duplicates("gsis_id").set_index("gsis_id").display_name
    out = {}
    for t, q in d.groupby("posteam"):
        q = q.sort_values("week")
        who = q.receiver_player_id.where(q["pass"] == 1, q.rusher_player_id)
        ids = list(who.value_counts().index)[:61]
        s = []
        for r, w in zip(q.itertuples(), who):
            is_pass = q.at[r.Index, "pass"]
            call = 0 if is_pass else {"left": 1, "middle": 2, "right": 3}.get(r.run_location, 4)
            hsh = {"L": 0, "M": 1, "R": 2}.get(r.starting_hash, 1)
            s.append(B62[int(r.week)] + B62[r.sit * 4 + r.look] + B62[call * 3 + hsh] + B62[int(r.success) * 4 + r.ok * 2 + r.ok0]
                     + "".join(divmod_36(int(np.nan_to_num(r.yards_gained)) + 40)) + (B62[ids.index(w)] if w in ids else "Z"))
        out[t] = ["".join(s), [name.get(i, i) for i in ids]]
    return out


def divmod_36(v):
    a, b = divmod(v, 36)
    return B62[a], B62[b]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    d = add_guesses(pd.concat([load(y) for y in SEASONS], ignore_index=True))
    t = checks(d)
    seasons = [[t_, y, round(r.ok * 100, 1), round(r.epa, 3)] for (y, t_), r in t.iterrows()]
    (OUT / "self_scout.json").write_text(json.dumps({"plays": pack(d[d.season == SEASON]), "seasons": seasons},
                                                    separators=(",", ":"), ensure_ascii=False))
    print("wrote self_scout")
