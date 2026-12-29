import os
import re
from pathlib import Path

import nflreadpy as nfl
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CACHE = Path("cfb_receiving.parquet")
TRAIN_CLASSES = range(2010, 2024)  # 3 full NFL seasons through 2025
COLLEGE_YEARS = range(2006, 2026)
BREAKOUT = 0.20


def fetch_college():
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    headers = {"Authorization": f"Bearer {os.environ['CFBD_API_KEY']}"}
    frames = []
    for year in COLLEGE_YEARS:
        r = requests.get(
            "https://api.collegefootballdata.com/stats/player/season",
            params={"year": year, "category": "receiving"},
            headers=headers,
            timeout=60,
        )
        r.raise_for_status()
        frames.append(pd.DataFrame(r.json()).assign(season=year))
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(CACHE)
    return df


def clean_name(name):
    name = re.sub(r"[^a-z ]", "", str(name).lower())
    return re.sub(r"\s+(jr|sr|ii|iii|iv|v)$", "", name).strip()


def clean_school(school):
    return re.sub(r"[^a-z]", "", str(school).replace("St.", "State").lower())


def college_seasons(raw):
    raw = raw.assign(stat=pd.to_numeric(raw["stat"], errors="coerce"))
    df = raw.pivot_table(
        index=["season", "playerId", "player", "team"],
        columns="statType",
        values="stat",
        aggfunc="sum",
    ).reset_index()
    totals = df.groupby(["season", "team"])[["YDS", "TD"]].transform("sum")
    df["dominator"] = (df[["YDS", "TD"]] / totals.replace(0, np.nan)).mean(axis=1)
    df["name_key"] = df["player"].map(clean_name)
    return df


def drafted_receivers():
    draft = nfl.load_draft_picks().to_pandas()
    draft = draft[(draft["position"] == "WR") & (draft["season"] >= TRAIN_CLASSES[0])]
    players = nfl.load_players().to_pandas()
    players = players.dropna(subset=["gsis_id"])[["gsis_id", "birth_date", "height", "weight"]]
    wr = draft.merge(players, on="gsis_id", how="left")
    wr = wr.rename(columns={"season": "draft_year", "pfr_player_name": "name"})

    stats = nfl.load_player_stats(seasons=True, summary_level="reg").to_pandas()
    early = stats.merge(wr[["gsis_id", "draft_year"]].dropna(), left_on="player_id", right_on="gsis_id")
    early = early[early["season"].between(early["draft_year"], early["draft_year"] + 2)]
    yards = early.groupby("gsis_id")["receiving_yards"].sum().rename("nfl_yards_3yr")

    wr = wr.merge(yards, on="gsis_id", how="left").fillna({"nfl_yards_3yr": 0})
    return wr[["gsis_id", "name", "college", "draft_year", "pick", "birth_date",
               "height", "weight", "nfl_yards_3yr"]]


def college_profile(row, college):
    c = college[(college["name_key"] == clean_name(row["name"]))
                & (college["season"] < row["draft_year"])]
    last = c.groupby("playerId")["season"].max()
    c = c[c["playerId"].isin(last[last >= row["draft_year"] - 2].index)]
    if c.empty:
        return pd.Series(dtype=float)

    same_school = c[c["team"].map(clean_school) == clean_school(row["college"])]
    pool = same_school if not same_school.empty else c
    c = c[c["playerId"] == pool.loc[pool["YDS"].idxmax(), "playerId"]]

    broke = c[c["dominator"] >= BREAKOUT]
    birth = pd.to_datetime(row["birth_date"])
    age = np.nan
    if not broke.empty and pd.notna(birth):
        age = (pd.Timestamp(int(broke["season"].min()), 9, 1) - birth).days / 365.25
    return pd.Series({
        "broke_out": float(not broke.empty),
        "breakout_age": age if not broke.empty else 23.0,
        "best_dominator": c["dominator"].max(),
    })


def build_dataset():
    college = college_seasons(fetch_college())
    wr = drafted_receivers()
    wr = wr.join(wr.apply(college_profile, axis=1, college=college))
    print(f"Matched to college data: {wr['best_dominator'].notna().mean():.0%} of {len(wr)} receivers")
    wr = wr.dropna(subset=["breakout_age", "best_dominator", "height", "weight", "pick"]).copy()
    wr["log_pick"] = np.log(wr["pick"])
    return wr.reset_index(drop=True)


def effect(df, feature, target, controls=(), n_boot=2000):
    cols = [feature, *controls]
    rng = np.random.default_rng(0)

    def fit(d):
        X = (d[cols] - d[cols].mean()) / d[cols].std()
        y = (d[target] - d[target].mean()) / d[target].std()
        return LinearRegression().fit(X, y).coef_[0]

    boots = [fit(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(n_boot)]
    low, high = np.percentile(boots, [2.5, 97.5])
    return f"{fit(df):+.2f}  (95% CI {low:+.2f} to {high:+.2f})"


def make_model():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))


def evaluate(df, features):
    pred = cross_val_predict(make_model(), df[features], df["nfl_yards_3yr"],
                             groups=df["draft_year"], cv=LeaveOneGroupOut())
    y = df["nfl_yards_3yr"]
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    wr = build_dataset()
    train = wr[wr["draft_year"].isin(TRAIN_CLASSES)]

    print("\nStandardized effects (an interval containing 0 means no clear effect)")
    for feature in ["breakout_age", "height"]:
        for target, controls in [("best_dominator", ()),
                                 ("nfl_yards_3yr", ()),
                                 ("nfl_yards_3yr", ("log_pick",))]:
            label = f"{feature} -> {target}" + (" | draft pick" if controls else "")
            print(f"{label:48} {effect(train, feature, target, controls)}")

    college_features = ["breakout_age", "broke_out", "best_dominator", "height", "weight"]
    feature_sets = {
        "draft pick only": ["log_pick"],
        "college + size": college_features,
        "pick + college + size": ["log_pick", *college_features],
    }
    print("\nOut-of-sample R^2 (each draft class held out)")
    for label, features in feature_sets.items():
        print(f"{label:24} {evaluate(train, features):.3f}")

    features = feature_sets["pick + college + size"]
    model = make_model().fit(train[features], train["nfl_yards_3yr"])
    recent = wr[wr["draft_year"] > TRAIN_CLASSES[-1]].copy()
    recent["predicted_yards_3yr"] = model.predict(recent[features]).round()
    print("\nRecent classes, predicted first 3 seasons")
    print(recent.nlargest(15, "predicted_yards_3yr")
          [["name", "draft_year", "pick", "breakout_age", "predicted_yards_3yr"]]
          .round(1).to_string(index=False))

    wr.to_csv("wr_dataset.csv", index=False)


if __name__ == "__main__":
    main()
