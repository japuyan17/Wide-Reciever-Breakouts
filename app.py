from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HIT_YARDS = 1500
BREAKOUT = 0.20
TRAITS = ["breakout_age", "best_dominator", "height", "weight"]
MODEL_FEATURES = ["breakout_age", "broke_out", "best_dominator", "height", "weight"]
RADAR = {"Early breakout": "breakout_age", "Dominator": "best_dominator",
         "Height": "height", "Weight": "weight"}


@st.cache_data
def load_data():
    return pd.read_csv("wr_dataset.csv")


@st.cache_resource
def fit_models(use_pick):
    df = load_data()
    features = MODEL_FEATURES + (["log_pick"] if use_pick else [])
    X, yards = df[features], df["nfl_yards_3yr"]
    hit = (yards >= HIT_YARDS).astype(int)
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    logit = make_pipeline(StandardScaler(), LogisticRegression())
    pred = cross_val_predict(ridge, X, yards, groups=df["draft_year"], cv=LeaveOneGroupOut())
    r2 = 1 - ((yards - pred) ** 2).sum() / ((yards - yards.mean()) ** 2).sum()
    return ridge.fit(X, yards), logit.fit(X, hit), features, r2


def comparisons(df, player, use_pick, k=5):
    cols = TRAITS + (["log_pick"] if use_pick else [])
    mean, std = df[cols].mean(), df[cols].std()
    Z = ((df[cols] - mean) / std).to_numpy()
    z = ((pd.Series(player)[cols] - mean) / std).to_numpy(dtype=float)
    distance = np.linalg.norm(Z - z, axis=1)
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(Z), (2, 20000))
    pairs = np.sort(np.linalg.norm(Z[i] - Z[j], axis=1))
    match = np.minimum(100 * (1 - np.searchsorted(pairs, distance) / len(pairs)), 99)
    return df.assign(match=match, distance=distance).nsmallest(k, "distance")


def percentiles(df, player):
    values = []
    for col in RADAR.values():
        share = (df[col] < player[col]).mean() + (df[col] == player[col]).mean() / 2
        values.append(100 * (1 - share if col == "breakout_age" else share))
    return values


def radar(df, player, name, comp):
    fig = go.Figure()
    for label, row, color in [(name, player, "#2a78d6"), (comp["name"], comp, "#eb6834")]:
        values = percentiles(df, row)
        axes = list(RADAR)
        fig.add_trace(go.Scatterpolar(r=values + values[:1], theta=axes + axes[:1], name=label,
                                      fill="toself", opacity=0.7, line_color=color))
    fig.update_layout(polar={"radialaxis": {"range": [0, 100]}}, margin={"t": 40, "b": 20},
                      legend={"orientation": "h"})
    return fig


def report(df, player, name, use_pick, pool):
    ridge, logit, features, r2 = fit_models(use_pick)
    X = pd.DataFrame([player])[features]
    yards = max(ridge.predict(X)[0], 0)
    odds = logit.predict_proba(X)[0, 1]
    base = (df["nfl_yards_3yr"] >= HIT_YARDS).mean()
    comps = comparisons(pool, player, use_pick)
    top = comps.iloc[0]

    a, b, c = st.columns(3)
    a.metric("Projected yards, first 3 seasons", f"{yards:,.0f}")
    b.metric(f"Chance of {HIT_YARDS:,}+ yards", f"{odds:.0%}", f"{(odds - base) * 100:+.0f} pts vs average")
    c.metric("Closest comparison", top["name"], f"{top['match']:.0f}% match", delta_color="off", delta_arrow="off")

    st.caption(f"This model explains about {max(r2, 0):.0%} of the variation in NFL yards on unseen "
               "draft classes. Use it to support film study, not replace it.")
    if not use_pick:
        st.warning("Without a draft pick, the projection is much less reliable.")

    st.plotly_chart(radar(df, player, name, top))
    st.caption("Percentiles against drafted receivers. Higher on 'Early breakout' means younger.")

    st.subheader("Most similar players")
    table = comps.assign(
        breakout=np.where(comps["broke_out"] == 1, comps["breakout_age"].round(1).astype(str), "Never"),
        dominator=(comps["best_dominator"] * 100).round(),
    )
    st.dataframe(
        table[["name", "match", "college", "draft_year", "pick", "breakout", "dominator",
               "height", "weight", "nfl_yards_3yr"]],
        hide_index=True,
        column_config={
            "name": "Player", "college": "College", "pick": "Pick", "breakout": "Breakout age",
            "draft_year": st.column_config.NumberColumn("Draft", format="%d"),
            "match": st.column_config.NumberColumn("Match", format="%.0f%%"),
            "dominator": st.column_config.NumberColumn("Dominator", format="%.0f%%"),
            "height": "Height (in)", "weight": "Weight (lb)",
            "nfl_yards_3yr": st.column_config.NumberColumn("NFL yards", format="%d"),
        },
    )


def prospect_form():
    with st.sidebar:
        st.header("Prospect")
        name = st.text_input("Name", "My Prospect")
        birth = st.date_input("Birth date", date(2005, 1, 1), min_value=date(1990, 1, 1))
        feet = st.number_input("Height (feet)", 5, 6, 6)
        inches = st.number_input("Height (inches)", 0, 11, 1)
        weight = st.number_input("Weight (lb)", 150, 270, 200)

        st.header("Best college season")
        yards = st.number_input("Receiving yards", 0, 2500, 900)
        tds = st.number_input("Receiving TDs", 0, 30, 8)
        team_yards = st.number_input("Team passing yards", 1, 7000, 3000)
        team_tds = st.number_input("Team passing TDs", 1, 70, 25)
        dominator = min((yards / team_yards + tds / team_tds) / 2, 1.0)
        st.metric("Dominator rating", f"{dominator:.0%}")

        broke_out = dominator >= BREAKOUT
        age = 23.0
        if broke_out:
            season = st.number_input(f"First season with {BREAKOUT:.0%}+ dominator", 2008, 2030, 2025)
            age = (date(season, 9, 1) - birth).days / 365.25
            st.metric("Breakout age", f"{age:.1f}")

        use_pick = st.checkbox("I have a projected draft pick", True)
        pick = st.number_input("Projected pick", 1, 262, 50) if use_pick else 1

    player = {"breakout_age": age, "broke_out": float(broke_out), "best_dominator": dominator,
              "height": feet * 12 + inches, "weight": weight, "log_pick": np.log(pick)}
    return name, player, use_pick


def main():
    st.set_page_config(page_title="WR Scouting", layout="wide")
    st.title("Wide Receiver Scouting")
    df = load_data()
    name, player, use_pick = prospect_form()
    new, existing = st.tabs(["Build a prospect", "Look up a player"])

    with new:
        report(df, player, name, use_pick, df)

    with existing:
        labels = df["name"] + " (" + df["draft_year"].astype(str) + ")"
        choice = st.selectbox("Player", labels.sort_values().index, format_func=labels.get)
        row = df.loc[choice]
        st.write(f"**Actual yards, first 3 seasons:** {row['nfl_yards_3yr']:,.0f}")
        st.caption("This player is part of the training data, so the projection is not a blind test.")
        report(df, row.to_dict(), row["name"], True, df.drop(index=choice))


main()
