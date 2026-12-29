import re
import tempfile
from pathlib import Path

import matplotlib
import nflreadpy as nfl
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CACHE = Path("college_receiving.parquet")
FIGURES = Path("figures")
REPO = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main"
COLLEGE_FILES = {y: f"pbp/parquet/play_by_play_{y}.parquet" for y in range(2004, 2022)}
COLLEGE_FILES[2022] = "cfb/pbp/parquet/play_by_play_2022.parquet"
TRAIN_CLASSES = range(2010, 2024)
BREAKOUT = 0.20
SCHOOL_ALIASES = {
    "southerncalifornia": "usc",
    "miamifl": "miami",
    "bostoncol": "bostoncollege",
    "mississippi": "olemiss",
    "centralflorida": "ucf",
    "alabirmingham": "uab",
    "northcarolinastate": "ncstate",
    "massachusetts": "umass",
    "southernmississippi": "southernmiss",
    "floridaintl": "floridainternational",
    "sanjosstate": "sanjosestate",
    "sanjosst": "sanjosestate",
}


def load_season(year, path):
    keys = ["game_id", "start.pos_team.name", "receiver_player_name", "yds_receiving", "pass_td"]
    with tempfile.NamedTemporaryFile(suffix=".parquet") as f:
        r = requests.get(f"{REPO}/{path}", timeout=300)
        r.raise_for_status()
        f.write(r.content)
        f.flush()
        plays = pq.read_table(f.name, columns=keys).to_pandas()
    plays = plays.dropna(subset=["receiver_player_name"])
    plays["pass_td"] = plays["pass_td"].fillna(False).astype(int)
    df = (plays.groupby(["receiver_player_name", "start.pos_team.name"])[["yds_receiving", "pass_td"]]
          .sum().reset_index())
    df.columns = ["player", "team", "YDS", "TD"]
    return df.assign(season=year)


def fetch_college():
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    df = pd.concat([load_season(y, p) for y, p in COLLEGE_FILES.items()], ignore_index=True)
    df.to_parquet(CACHE)
    return df


def clean_name(name):
    name = re.sub(r"[^a-z ]", "", str(name).lower())
    return re.sub(r"\s+(jr|sr|ii|iii|iv|v)$", "", name).strip()


def clean_school(school):
    key = re.sub(r"[^a-z]", "", str(school).replace("St.", "State").lower())
    return SCHOOL_ALIASES.get(key, key)


def college_seasons(df):
    totals = df.groupby(["season", "team"])[["YDS", "TD"]].transform("sum")
    df["dominator"] = (df[["YDS", "TD"]] / totals.replace(0, np.nan)).mean(axis=1)
    df["name_key"] = df["player"].map(clean_name)
    df["school_key"] = df["team"].map(clean_school)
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


def college_profile(row, college, threshold=BREAKOUT):
    c = college[(college["name_key"] == clean_name(row["name"]))
                & college["season"].between(row["draft_year"] - 6, row["draft_year"] - 1)]
    final = c[c["school_key"] == clean_school(row["college"])]
    if final.empty or final["season"].max() < row["draft_year"] - 2:
        return pd.Series(dtype=float)
    c = pd.concat([final, c[c["season"] < final["season"].min()]])

    broke = c[c["dominator"] >= threshold]
    birth = pd.to_datetime(row["birth_date"])
    age = np.nan
    if not broke.empty and pd.notna(birth):
        age = (pd.Timestamp(int(broke["season"].min()), 9, 1) - birth).days / 365.25
    return pd.Series({
        "broke_out": float(not broke.empty),
        "breakout_age": age if not broke.empty else 23.0,
        "best_dominator": c["dominator"].max(),
    })


def build_dataset(wr, college, threshold=BREAKOUT):
    wr = wr.join(wr.apply(college_profile, axis=1, college=college, threshold=threshold))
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


def bar_chart(ax, table, title, ylabel, fmt):
    bars = ax.bar(table.index.astype(str), table["mean"], color="#2a78d6", width=0.6)
    ax.bar_label(bars, labels=[fmt.format(v) for v in table["mean"]], padding=3)
    ax.set_xticks(range(len(table)), [f"{i}\nn={n}" for i, n in zip(table.index, table["count"])])
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=160)
    plt.close(fig)


def make_figures(df, scores):
    FIGURES.mkdir(exist_ok=True)
    age = pd.cut(df["breakout_age"].where(df["broke_out"] == 1), [0, 19, 20, 21, 30],
                 labels=["Under 19", "19 to 20", "20 to 21", "21+"], right=False)
    age = age.cat.add_categories("Never").fillna("Never")
    table = df.groupby(age, observed=False)["nfl_yards_3yr"].agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bar_chart(ax, table, "NFL receiving yards by college breakout age", "Mean yards, first 3 seasons", "{:,.0f}")
    save(fig, "breakout_age.png")

    height = pd.cut(df["height"], [0, 71, 73, 75, 90], labels=['<5\'11"', '5\'11"-6\'0"', '6\'1"-6\'2"', '6\'3"+'], right=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, col, title, ylabel, fmt in [
        (axes[0], "best_dominator", "College: best dominator", "Mean share", "{:.0%}"),
        (axes[1], "nfl_yards_3yr", "NFL: yards, first 3 seasons", "Mean yards", "{:,.0f}"),
    ]:
        bar_chart(ax, df.groupby(height, observed=False)[col].agg(["mean", "count"]), title, ylabel, fmt)
    save(fig, "height.png")

    fig, ax = plt.subplots(figsize=(8, 3))
    bars = ax.barh(list(scores)[::-1], list(scores.values())[::-1], color="#2a78d6", height=0.6)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_title("Out-of-sample R-squared by feature set", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.1)
    save(fig, "model_comparison.png")


def main():
    college = college_seasons(fetch_college())
    receivers = drafted_receivers()
    receivers = receivers[receivers["draft_year"].isin(TRAIN_CLASSES)].reset_index(drop=True)
    wr = build_dataset(receivers, college)
    print(f"Analyzed {len(wr)} of {len(receivers)} drafted receivers ({len(wr) / len(receivers):.0%})")

    print("\nStandardized effects (an interval containing 0 means no clear effect)")
    broke = wr[wr["broke_out"] == 1]
    for label_suffix, data, feature in [("", wr, "breakout_age"),
                                        (" (broke out only)", broke, "breakout_age"),
                                        ("", wr, "height")]:
        for target, controls in [("best_dominator", ()),
                                 ("nfl_yards_3yr", ()),
                                 ("nfl_yards_3yr", ("log_pick",))]:
            label = f"{feature}{label_suffix} -> {target}" + (" | pick" if controls else "")
            print(f"{label:62} {effect(data, feature, target, controls)}")

    college_features = ["breakout_age", "broke_out", "best_dominator", "height", "weight"]
    feature_sets = {
        "Draft pick only": ["log_pick"],
        "College + size": college_features,
        "Pick + college + size": ["log_pick", *college_features],
    }
    scores = {label: evaluate(wr, f) for label, f in feature_sets.items()}
    print("\nOut-of-sample R^2 (each draft class held out)")
    for label, score in scores.items():
        print(f"{label:24} {score:.3f}")

    print("\nBreakout threshold sensitivity (breakout age -> NFL yards | pick)")
    for threshold in [0.15, 0.20, 0.30]:
        d = build_dataset(receivers, college, threshold)
        print(f"{threshold:.0%}  {effect(d, 'breakout_age', 'nfl_yards_3yr', ('log_pick',))}")

    make_figures(wr, scores)
    wr.to_csv("wr_dataset.csv", index=False)


if __name__ == "__main__":
    main()
