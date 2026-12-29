import base64
from datetime import date
from html import escape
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
AMBER, ORANGE, PINK, BLUE, GRID = "#FFC15E", "#FF7A45", "#E0529C", "#5B8CFF", "rgba(255,255,255,.09)"
PHOTO_PAGE = ("https://commons.wikimedia.org/wiki/"
              "File:Lambeau_Field,_Green_Bay,_Wisconsin_(9181850538).jpg")
PHOTO_URL = ("https://commons.wikimedia.org/wiki/Special:FilePath/"
             "Lambeau_Field,_Green_Bay,_Wisconsin_(9181850538).jpg?width=2400")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
html, body, p, label, input, button, h1, h2, h3, div[data-baseweb] { font-family: 'Outfit', sans-serif !important; }
.stApp { background:
    radial-gradient(circle at 12% 0%, rgba(224,82,156,.28), transparent 38%),
    radial-gradient(circle at 92% 18%, rgba(91,140,255,.24), transparent 40%),
    radial-gradient(circle at 55% 100%, rgba(255,122,69,.20), transparent 45%), #07060F; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { display: none; }
.block-container { max-width: 1240px; padding: 32px 32px 48px; }
[data-testid="stVerticalBlock"], [data-testid="stHorizontalBlock"] { gap: 24px; }
[class*="st-key-card"] { background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.09);
    border-radius: 24px; padding: 24px; }
[class*="st-key-card"] [data-testid="stVerticalBlock"] { gap: 16px; }
h1 { font-size: 3rem !important; font-weight: 700 !important; letter-spacing: -.02em; padding: 0 !important; }
h3 { font-size: 1.4rem !important; font-weight: 600 !important; padding: 0 !important; }
[data-testid="stWidgetLabel"] p { font-size: 1rem; font-weight: 500; color: #C9C4DC; }
.stButton button { border-radius: 999px; padding: 8px 24px; }
.stButton button[kind="primary"] { background: linear-gradient(90deg, #FF7A45, #E0529C); border: 0;
    padding: 16px 40px; box-shadow: 0 8px 32px rgba(224,82,156,.4); }
.stButton button[kind="primary"] p { font-size: 1.35rem; font-weight: 600; color: white; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 24px; }
.tile { border-radius: 24px; padding: 24px; min-height: 184px; display: flex; flex-direction: column;
    align-items: center; justify-content: space-between; border: 1px solid rgba(255,255,255,.08); }
.tile span { font-size: 1rem; color: #C9C4DC; }
.big { font-size: 2.8rem; font-weight: 600; line-height: 112px; }
.ring { width: 112px; height: 112px; border-radius: 50%; display: grid; place-items: center; }
.ring b { width: 92px; height: 92px; border-radius: 50%; background: #100E1D; display: grid;
    place-items: center; font-size: 1.7rem; font-weight: 600; }
.match { font-size: 4rem; font-weight: 700; line-height: 1.05; letter-spacing: -.03em; }
.match small { display: block; font-size: 1.2rem; font-weight: 400; color: #C9C4DC; letter-spacing: 0; }
@media (max-width: 800px) { .tiles { grid-template-columns: repeat(2, 1fr); } .match { font-size: 2.6rem; } }
</style>
"""

HOME_CSS = """
<style>
.stApp { background: linear-gradient(100deg, rgba(7,6,15,.92) 0%, rgba(7,6,15,.55) 50%, rgba(224,82,156,.22) 100%),
    url('PHOTO') center / cover fixed, #07060F; }
.hero { padding-top: 10vh; }
.hero h1 { font-size: clamp(3.5rem, 8vw, 7.5rem) !important; line-height: .98; max-width: 800px; margin: 0; }
.hero p { font-size: 1.5rem; font-weight: 300; margin-top: 8px; max-width: 560px; }
.credit { position: fixed; bottom: 12px; left: 0; right: 0; text-align: center; font-size: .65rem; opacity: .7; }
.credit a { color: inherit; }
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


def card(key):
    return st.container(key=f"card_{key}", height="stretch")


def style(fig, height, **layout):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font={"family": "Outfit, sans-serif", "size": 15, "color": "#EDEAF7"},
                      margin={"l": 8, "r": 40, "t": 40, "b": 8},
                      legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0}, **layout)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def ratings_chart(df, player, name, comp):
    fig = go.Figure()
    for label, row, color in [(name, player, AMBER), (comp["name"], comp, BLUE)]:
        values = percentiles(df, row)
        fig.add_bar(y=list(RATINGS), x=values, name=label, orientation="h", marker_color=color,
                    text=values, textposition="outside", cliponaxis=False)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 108], title="Percentile")
    style(fig, 400, barmode="group", bargap=0.35, bargroupgap=0.1, barcornerradius=8)


def landscape_chart(df, player, name, projection):
    d = df[df["broke_out"] == 1]
    fig = go.Figure(go.Scatter(x=d["breakout_age"], y=d["nfl_yards_3yr"], mode="markers",
                               name="Drafted receivers", text=d["name"],
                               marker={"size": 9, "color": BLUE, "opacity": 0.55},
                               hovertemplate="%{text}<br>Age %{x:.1f}<br>%{y:,.0f} yards<extra></extra>"))
    if player["broke_out"]:
        fig.add_scatter(x=[player["breakout_age"]], y=[projection], mode="markers", name=name,
                        marker={"size": 24, "color": AMBER, "symbol": "star",
                                "line": {"color": "white", "width": 1.5}})
    fig.update_xaxes(title="Breakout age")
    fig.update_yaxes(title="3-year NFL yards")
    style(fig, 400)


def outcomes_chart(comps, projection):
    d = comps.sort_values("nfl_yards_3yr")
    labels = d["name"] + " (" + d["draft_year"].astype(int).astype(str) + ")"
    colors = np.where(d["nfl_yards_3yr"] >= HIT_YARDS, PINK, BLUE)
    fig = go.Figure(go.Bar(y=labels, x=d["nfl_yards_3yr"], orientation="h", marker_color=colors,
                           text=d["nfl_yards_3yr"].map("{:,.0f}".format), textposition="outside",
                           cliponaxis=False))
    fig.add_vline(x=projection, line_color=AMBER, line_width=2, line_dash="dash",
                  annotation_text="Projection", annotation_position="top")
    fig.update_xaxes(title="NFL receiving yards, first 3 seasons")
    style(fig, 520, bargap=0.3, barcornerradius=8)


def ring(label, share, color, tint):
    return (f'<div class="tile" style="background:{tint}"><span>{label}</span>'
            f'<div class="ring" style="background:conic-gradient({color} {share:.0%}, rgba(255,255,255,.1) 0)">'
            f'<b>{share:.0%}</b></div></div>')


def report(df, player, name, use_pick, pool):
    ridge, logit, features, r2 = fit_models(use_pick)
    X = pd.DataFrame([player])[features]
    yards = max(ridge.predict(X)[0], 0)
    odds = logit.predict_proba(X)[0, 1]
    base = (df["nfl_yards_3yr"] >= HIT_YARDS).mean()
    comps = comparisons(pool, player, use_pick, k=12)
    top = comps.iloc[0]

    st.html(f'<div class="match"><small>{escape(name)} is most like</small>{escape(top["name"])}</div>')
    st.html('<div class="tiles">'
            '<div class="tile" style="background:rgba(255,122,69,.14)"><span>3-year NFL yards</span>'
            f'<div class="big">{yards:,.0f}</div></div>'
            + ring(f"Chance of {HIT_YARDS:,}+ yards", odds, PINK, "rgba(224,82,156,.14)")
            + ring("Profile match", top["match"] / 100, BLUE, "rgba(91,140,255,.14)")
            + ring("Dominator rating", player["best_dominator"], AMBER, "rgba(255,193,94,.12)")
            + "</div>")
    st.write(f"The average drafted receiver has a {base:.0%} chance of reaching {HIT_YARDS:,} yards. "
             f"This model explains about {max(r2, 0):.0%} of the differences between players, "
             "so use it alongside film study.")

    left, right = st.columns(2, gap="medium")
    with left, card("ratings"):
        st.subheader("Head to head")
        ratings_chart(df, player, name, top)
    with right, card("landscape"):
        st.subheader("Breakout age and NFL yards")
        landscape_chart(df, player, name, yards)

    with card("outcomes"):
        hits = int((comps["nfl_yards_3yr"] >= HIT_YARDS).sum())
        st.subheader(f"{hits} of the {len(comps)} closest matches reached {HIT_YARDS:,} yards")
        outcomes_chart(comps, yards)


def prospect_form():
    a, b, c = st.columns(3, gap="medium")
    with a, card("player"):
        st.subheader("Player")
        name = st.text_input("Name", "My Prospect")
        birth = st.date_input("Birth date", date(2005, 1, 1), min_value=date(1990, 1, 1))
        left, right = st.columns(2)
        feet = left.number_input("Feet", 5, 6, 6)
        inches = right.number_input("Inches", 0, 11, 1)
        weight = st.number_input("Weight (pounds)", 150, 270, 200)
    with b, card("season"):
        st.subheader("Best season")
        yards = st.number_input("Receiving yards", 0, 2500, 900)
        tds = st.number_input("Receiving TDs", 0, 30, 8)
        team_yards = st.number_input("Team passing yards", 1, 7000, 3000)
        team_tds = st.number_input("Team passing TDs", 1, 70, 25)
    with c, card("breakout"):
        st.subheader("Breakout")
        dominator = min((yards / team_yards + tds / team_tds) / 2, 1.0)
        broke_out = dominator >= BREAKOUT
        age = 23.0
        if broke_out:
            season = st.number_input("First season at 20%+ dominator", 2008, 2030, 2025)
            age = (date(season, 9, 1) - birth).days / 365.25
            st.write(f"Breakout age: **{age:.1f}**")
        else:
            st.write(f"A {dominator:.0%} dominator is below the 20% breakout mark.")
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
    st.html(HOME_CSS.replace("PHOTO", photo()))
    st.html('<div class="hero"><h1>Find your next WR1</h1>'
            "<p>Enter a college receiver and see which NFL player his profile matches.</p></div>")
    st.button("Build a prospect and see his NFL match", type="primary", on_click=go_to, args=("scout",))
    if not Path(__file__).with_name("hero.jpg").exists():
        st.html(f'<div class="credit">Photo: Lambeau Field, via <a href="{PHOTO_PAGE}">Wikimedia Commons</a></div>')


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
