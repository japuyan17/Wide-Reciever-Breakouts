import base64
from datetime import date
from pathlib import Path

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
RATINGS = {"Early breakout": "breakout_age", "Production": "best_dominator",
           "Height": "height", "Weight": "weight"}
NAVY, RED, GOLD, SKY, WHITE = "#013369", "#D50A0A", "#FFB612", "#8FB8E8", "#FFFFFF"
PHOTO_URL = ("https://commons.wikimedia.org/wiki/Special:FilePath/"
             "Lambeau_Field,_Green_Bay,_Wisconsin_(9181850538).jpg?width=2000")

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@500;600&family=Barlow+Condensed:wght@700;800&display=swap');
html, body, p, label, input, button, li {{ font-family: 'Barlow', sans-serif !important; }}
h1, h2, h3, [data-testid="stMetricValue"] {{
    font-family: 'Barlow Condensed', sans-serif !important; text-transform: uppercase; }}
h2 {{ font-size: 2.4rem !important; border-left: 10px solid {RED}; padding-left: 16px !important; }}
[data-testid="stWidgetLabel"] p, [data-testid="stMetricLabel"] p {{ font-size: 1.15rem !important; font-weight: 600; }}
[data-testid="stMetric"] {{ background: #0A2450; border-top: 6px solid {RED}; padding: 18px 22px; }}
[data-testid="stMetricValue"] {{ font-size: 3.6rem !important; color: {GOLD}; }}
.stButton button[kind="primary"] {{ width: 100%; padding: 24px; border-radius: 6px; }}
.stButton button[kind="primary"] p {{ font-size: 1.8rem; font-weight: 600; }}
.hero {{ min-height: 460px; display: flex; flex-direction: column; justify-content: flex-end;
    padding: 48px; margin-bottom: 24px; border-bottom: 10px solid {RED};
    background-size: cover; background-position: center; }}
.hero h1 {{ font-size: 5.5rem; line-height: 1; margin: 0; color: {WHITE}; }}
.hero p {{ font-size: 1.6rem; margin: 12px 0 0; color: {WHITE}; }}
</style>
"""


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
    for col in RATINGS.values():
        share = (df[col] < player[col]).mean() + (df[col] == player[col]).mean() / 2
        values.append(round(100 * (1 - share if col == "breakout_age" else share)))
    return values


def style(fig, height, **layout):
    fig.update_layout(height=height, paper_bgcolor="#0A2450", plot_bgcolor="#0A2450",
                      font={"family": "Barlow, sans-serif", "size": 18, "color": WHITE},
                      margin={"l": 20, "r": 30, "t": 60, "b": 40},
                      legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"}, **layout)
    fig.update_xaxes(gridcolor="#2B4773", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#2B4773", zeroline=False, automargin=True)
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def ratings_chart(df, player, name, comp):
    fig = go.Figure()
    for label, row, color in [(name, player, GOLD), (comp["name"], comp, SKY)]:
        values = percentiles(df, row)
        fig.add_bar(y=list(RATINGS), x=values, name=label, orientation="h", marker_color=color,
                    text=values, textposition="outside", cliponaxis=False)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 108], title="Percentile among drafted receivers")
    style(fig, 440, barmode="group")


def outcomes_chart(comps, projection):
    d = comps.sort_values("nfl_yards_3yr")
    labels = d["name"] + " (" + d["draft_year"].astype(int).astype(str) + ")"
    colors = np.where(d["nfl_yards_3yr"] >= HIT_YARDS, GOLD, SKY)
    fig = go.Figure(go.Bar(y=labels, x=d["nfl_yards_3yr"], orientation="h", marker_color=colors,
                           text=d["nfl_yards_3yr"].map("{:,.0f}".format), textposition="outside",
                           cliponaxis=False))
    fig.add_vline(x=projection, line_color=WHITE, line_width=3, line_dash="dash",
                  annotation_text="Projection", annotation_position="top")
    fig.update_xaxes(title="NFL receiving yards, first 3 seasons")
    style(fig, 560)


def landscape_chart(df, player, name, projection):
    d = df[df["broke_out"] == 1]
    fig = go.Figure(go.Scatter(x=d["breakout_age"], y=d["nfl_yards_3yr"], mode="markers",
                               name="Drafted receivers", text=d["name"],
                               marker={"size": 10, "color": SKY, "opacity": 0.6},
                               hovertemplate="%{text}<br>Age %{x:.1f}<br>%{y:,.0f} yards<extra></extra>"))
    fig.add_scatter(x=[player["breakout_age"]], y=[projection], mode="markers", name=name,
                    marker={"size": 26, "color": GOLD, "symbol": "star",
                            "line": {"color": WHITE, "width": 2}})
    fig.update_xaxes(title="Breakout age")
    fig.update_yaxes(title="3-year NFL yards")
    style(fig, 500)


def report(df, player, name, use_pick, pool):
    ridge, logit, features, r2 = fit_models(use_pick)
    X = pd.DataFrame([player])[features]
    yards = max(ridge.predict(X)[0], 0)
    odds = logit.predict_proba(X)[0, 1]
    base = (df["nfl_yards_3yr"] >= HIT_YARDS).mean()
    comps = comparisons(pool, player, use_pick, k=12)
    top = comps.iloc[0]

    st.header(f"{name} is most like {top['name']}")
    a, b, c = st.columns(3)
    a.metric("3-year NFL yards", f"{yards:,.0f}")
    b.metric(f"Chance of {HIT_YARDS:,}+ yards", f"{odds:.0%}")
    c.metric("Profile match", f"{top['match']:.0f}%")
    st.write(f"The average drafted receiver has a {base:.0%} chance of reaching {HIT_YARDS:,} yards. "
             f"This model explains about {max(r2, 0):.0%} of the differences between players, "
             "so use it alongside film study.")

    st.header("Head to head")
    ratings_chart(df, player, name, top)

    st.header("How similar players turned out")
    hits = int((comps["nfl_yards_3yr"] >= HIT_YARDS).sum())
    st.write(f"{hits} of the {len(comps)} closest matches reached {HIT_YARDS:,} yards (shown in gold).")
    outcomes_chart(comps, yards)

    if player["broke_out"]:
        st.header("Where he fits")
        landscape_chart(df, player, name, yards)


def prospect_form():
    a, b, c = st.columns(3, gap="large")
    with a:
        name = st.text_input("Prospect name", "My Prospect")
        birth = st.date_input("Birth date", date(2005, 1, 1), min_value=date(1990, 1, 1))
        feet = st.number_input("Height (feet)", 5, 6, 6)
        inches = st.number_input("Height (inches)", 0, 11, 1)
        weight = st.number_input("Weight (pounds)", 150, 270, 200)
    with b:
        yards = st.number_input("Best season receiving yards", 0, 2500, 900)
        tds = st.number_input("Best season receiving TDs", 0, 30, 8)
        team_yards = st.number_input("Team passing yards that season", 1, 7000, 3000)
        team_tds = st.number_input("Team passing TDs that season", 1, 70, 25)
    with c:
        dominator = min((yards / team_yards + tds / team_tds) / 2, 1.0)
        broke_out = dominator >= BREAKOUT
        age = 23.0
        st.write(f"He produced **{dominator:.0%}** of his team's receiving yards and TDs.")
        if broke_out:
            season = st.number_input("First season at 20% or higher", 2008, 2030, 2025)
            age = (date(season, 9, 1) - birth).days / 365.25
            st.write(f"Breakout age: **{age:.1f}**")
        use_pick = st.toggle("Use draft pick", True)
        pick = st.number_input("Projected pick", 1, 262, 50) if use_pick else 1

    player = {"breakout_age": age, "broke_out": float(broke_out), "best_dominator": dominator,
              "height": feet * 12 + inches, "weight": weight, "log_pick": np.log(pick)}
    return name, player, use_pick


def go_to(page):
    st.session_state.page = page


def photo():
    local = Path(__file__).with_name("hero.jpg")
    if local.exists():
        return "data:image/jpeg;base64," + base64.b64encode(local.read_bytes()).decode()
    return PHOTO_URL


def home():
    st.html(f"""<div class="hero" style="background-image:
        linear-gradient(rgba(1,51,105,.15), rgba(1,51,105,.92)), url('{photo()}')">
        <h1>Find your next WR1</h1>
        <p>Enter a college receiver and see which NFL player his profile matches.</p></div>""")
    st.button("Build a prospect and see his NFL match", type="primary", on_click=go_to, args=("scout",))
    if not Path(__file__).with_name("hero.jpg").exists():
        st.write("Photo: Lambeau Field, from Wikimedia Commons.")


def scout():
    st.button("Back to home", on_click=go_to, args=("home",))
    st.title("Build your prospect")
    df = load_data()
    source = st.radio("Who do you want to scout?", ["A new prospect", "A player in the dataset"],
                      horizontal=True)
    if source == "A new prospect":
        name, player, use_pick = prospect_form()
        report(df, player, name, use_pick, df)
    else:
        labels = df["name"] + " (" + df["draft_year"].astype(str) + ")"
        choice = st.selectbox("Player", labels.sort_values().index, format_func=labels.get)
        row = df.loc[choice]
        st.write(f"He actually had **{row['nfl_yards_3yr']:,.0f}** yards in his first 3 seasons. "
                 "The model trained on him, so this is not a blind test.")
        report(df, row.to_dict(), row["name"], True, df.drop(index=choice))


def main():
    st.set_page_config(page_title="WR Scouting", layout="wide")
    st.html(CSS)
    if st.session_state.get("page") == "scout":
        scout()
    else:
        home()


main()
