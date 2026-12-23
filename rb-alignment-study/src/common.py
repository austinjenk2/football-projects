"""Shared pieces: snap geometry, width buckets, team gaps and stability tests."""
import numpy as np
import pandas as pd

KEYS = ["gameId", "playId"]
WIDTH_BINS = [0, 2.1, 2.8, 99]
WIDTH_LABELS = ["Tight (<2.1 yds)", "Middle (2.1-2.8)", "Wide (2.8+)"]
DEPTH_BINS = [-99, 0, 1 / 3, 99]
DEPTH_LABELS = ["In front of QB", "Up to a foot behind", "A foot or more behind"]


def flip_field(df, cols):
    """Rotate plays so every offense drives toward +x. cols = [(x, y), ...]."""
    sign = np.where(df["playDirection"].astype(str) == "right", 1, -1)
    for x, y in cols:
        df[x] = df[x] * sign
        df[y] = df[y] * sign
    return df


def rate_table(df, by):
    return df.groupby(by, observed=True)["route"].agg(route_rate="mean", snaps="size")


def add_buckets(df):
    df["width_bucket"] = pd.cut(df["width"], WIDTH_BINS, right=False, labels=WIDTH_LABELS)
    df["depth_bucket"] = pd.cut(df["behind_qb"], DEPTH_BINS, right=False, labels=DEPTH_LABELS)
    df["wide"] = df["width"] >= df["width"].median()
    return df


def gap(df):
    """Route rate when wide minus route rate when tight (split at the league median)."""
    return df.loc[df["wide"], "route"].mean() - df.loc[~df["wide"], "route"].mean()


def team_gaps(df, min_snaps=20):
    out = {}
    for team, d in df.groupby("possessionTeam"):
        if min(d["wide"].sum(), (~d["wide"]).sum()) >= min_snaps:
            out[team] = gap(d)
    return pd.Series(out, dtype=float).sort_values(ascending=False)


def team_table(df):
    rows = []
    for team, d in df.groupby("possessionTeam"):
        w, t = d.loc[d["wide"], "route"], d.loc[~d["wide"], "route"]
        g = w.mean() - t.mean()
        se = np.sqrt(w.var() / len(w) + t.var() / len(t))
        rows.append((team, len(w), w.mean(), len(t), t.mean(), g, g - 1.96 * se, g + 1.96 * se))
    cols = ["team", "wide_snaps", "wide_route_rate", "tight_snaps", "tight_route_rate",
            "gap", "gap_low", "gap_high"]
    return pd.DataFrame(rows, columns=cols).sort_values("gap", ascending=False).round(3)


def stability(first, second, k=8, min_snaps=20):
    """Pick the k biggest and smallest gaps in `first`; see what they did in `second`."""
    g = team_gaps(first, min_snaps)
    rows = []
    for name, teams in (("biggest", g.index[:k]), ("smallest", g.index[-k:])):
        rows.append((name, gap(first[first["possessionTeam"].isin(teams)]),
                     gap(second[second["possessionTeam"].isin(teams)])))
    return pd.DataFrame(rows, columns=["group", "first_stretch", "second_stretch"]).round(3)


def report(df, name, first, second, outdir, min_snaps=20):
    print(f"\n{name}: {len(df):,} snaps, {df['route'].mean():.1%} ran a route")
    print("\nBy width\n", rate_table(df, "width_bucket").round(3))
    print("\nBy depth\n", rate_table(df, "depth_bucket").round(3))
    teams = team_table(df)
    print(f"\nAverage team gap: {teams['gap'].mean():.3f}")
    s = stability(first, second, min_snaps=min_snaps)
    print("\nDo team tells last?\n", s.to_string(index=False))
    outdir.mkdir(exist_ok=True)
    teams.to_csv(outdir / f"team_gaps_{name}.csv", index=False)
    rate_table(df, ["depth_bucket", "width_bucket"]).round(3).to_csv(outdir / f"route_rate_{name}.csv")
