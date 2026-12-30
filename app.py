import base64
import io
from datetime import date
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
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
HUE = 255
PHOTO_FILE = "CenturyLink_Field_in_soccer_configuration_from_Stadium_Place.jpg"
PHOTO_PAGE = f"https://commons.wikimedia.org/wiki/File:{PHOTO_FILE}"
PHOTO_URL = f"https://commons.wikimedia.org/wiki/Special:FilePath/{PHOTO_FILE}?width=2000"
OWN_PHOTO_CREDIT = ""


def shade(lightness, chroma=0.12):
    angle = np.radians(HUE)
    a, b = chroma * np.cos(angle), chroma * np.sin(angle)
    lms = np.array([lightness + 0.3963377774 * a + 0.2158037573 * b,
                    lightness - 0.1055613458 * a - 0.0638541728 * b,
                    lightness - 0.0894841775 * a - 1.2914855480 * b]) ** 3
    rgb = np.array([[4.0767416621, -3.3077115913, 0.2309699292],
                    [-1.2684380046, 2.6097574011, -0.3413193965],
                    [-0.0041960863, -0.7034186147, 1.7076147010]]) @ lms
    rgb = np.clip(rgb, 0, 1)
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return "#" + "".join(f"{round(v * 255):02x}" for v in rgb)


def eased(color, start, end, reach=100, steps=8):
    stops = []
    for t in np.linspace(0, 1, steps + 1):
        alpha = start + (end - start) * t * t * (3 - 2 * t)
        stops.append(f"{color}{round(alpha * 255):02x} {t * reach:.1f}%")
    return ", ".join(stops)


INK, SURFACE, TEXT, MUTED = shade(0.14, 0.035), shade(0.23, 0.05), shade(0.98, 0.008), shade(0.84, 0.04)
BRIGHT, MID, DIM, DEEP = shade(0.90, 0.055), shade(0.68, 0.13), shade(0.52, 0.12), shade(0.40, 0.12)
GRID = shade(0.34, 0.04)

THEME = f"""<style>
:root {{ --ink: {INK}; --surface: {SURFACE}; --text: {TEXT}; --muted: {MUTED};
    --bright: {BRIGHT}; --mid: {MID}; --deep: {DEEP}; --grid: {GRID}; --shadow: {shade(0.09, 0.07)}b3; }}
.stApp {{ background:
    radial-gradient(ellipse at 10% 0%, {eased(DEEP, 0.6, 0, 55)}),
    radial-gradient(ellipse at 95% 45%, {eased(DIM, 0.3, 0, 55)}), {INK}; }}
.stButton button[kind="primary"] {{ background: linear-gradient(90deg, {eased(DIM, 1, 0)}), {DEEP}; }}
mark {{ background: linear-gradient(90deg, {eased(DIM, 1, 0.55)}); }}
</style>"""

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@500;600;700&display=swap');
html, body, p, label, input, button, h1, h2, h3, summary, div[data-baseweb] {
    font-family: 'Outfit', sans-serif !important; font-weight: 500; }
code, pre { font-family: Menlo, Consolas, "DejaVu Sans Mono", monospace !important;
    font-variant-numeric: slashed-zero; font-feature-settings: "zero"; }
pre { background: var(--ink); border-radius: 16px; padding: 16px; margin: 0; white-space: pre-wrap; }
.stApp, [data-testid="stMain"] { overflow-x: clip; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { display: none; }
.block-container { max-width: 1120px; padding: 32px 24px 48px; }
[data-testid="stVerticalBlock"], [data-testid="stHorizontalBlock"] { gap: 24px; }
[class*="st-key-card"] { background: var(--surface); border: 0; border-radius: 24px; padding: 24px;
    box-shadow: 0 16px 40px var(--shadow); }
[class*="st-key-card"] [data-testid="stVerticalBlock"] { gap: 16px; }
h1 { font-size: clamp(2rem, 6vw, 3rem) !important; font-weight: 700 !important; padding: 0 !important; }
h3 { font-size: 1.4rem !important; font-weight: 600 !important; padding: 0 !important; }
[data-testid="stWidgetLabel"] p { font-size: 1rem; color: var(--muted); }
.stButton button { border-radius: 999px; padding: 8px 24px; }
.stButton button p { white-space: nowrap; }
.stButton button[kind="primary"] { border: 0; padding: 16px clamp(16px, 4vw, 32px);
    box-shadow: 0 8px 32px var(--shadow); }
.stButton button[kind="primary"] p { font-size: clamp(.875rem, 4vw, 1.25rem); font-weight: 600; color: var(--text); }
mark { color: var(--text); border-radius: .12em; padding: 0 .2em; margin: 0 -.2em;
    -webkit-box-decoration-break: clone; box-decoration-break: clone; }
.tiles { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 24px; }
.tile { border-radius: 24px; padding: 24px; background: var(--surface); box-shadow: 0 16px 40px var(--shadow);
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 16px; }
.tile span { font-size: 1rem; color: var(--muted); }
.big { font-size: 2.8rem; font-weight: 700; line-height: 112px; }
.ring { width: 112px; height: 112px; border-radius: 50%; display: grid; place-items: center; }
.ring b { width: 88px; height: 88px; border-radius: 50%; background: var(--surface); display: grid;
    place-items: center; font-size: 1.7rem; font-weight: 700; }
.match { font-size: clamp(2.2rem, 8vw, 4rem); font-weight: 700; line-height: 1.15; overflow-wrap: anywhere; }
.match small { display: block; font-size: 1.2rem; font-weight: 500; color: var(--muted); margin-bottom: 12px; }
.verdict { font-size: 1.5rem; font-weight: 700; margin-top: 16px; }
.quote { position: relative; margin: 0; padding: 0; border: 0; font-size: 1.3rem; font-weight: 600; }
.quote::before { content: "\\201C"; position: absolute; right: 100%; margin-right: 2px; }
.quote::after { content: "\\201D"; }
@keyframes appear { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: none; } }
.st-key-hero, .tiles { animation: appear .5s cubic-bezier(.2, .7, .2, 1) both; }
@media (max-width: 640px) { .tiles { grid-template-columns: minmax(0, 1fr); } }
@media (prefers-reduced-motion: reduce) { .st-key-hero, .tiles { animation: none; } }
</style>"""


def home_css(photo_url):
    return f"""<style>
.stApp {{ background: linear-gradient(90deg, {eased(INK, 0.94, 0.25)}), url('{photo_url}') center / cover, {INK}; }}
.st-key-hero {{ min-height: calc(100svh - 80px); justify-content: center; }}
.hero h1 {{ font-size: clamp(2.6rem, 9vw, 7rem) !important; line-height: 1.1; margin: 0; }}
.hero p {{ font-size: clamp(1.1rem, 2.5vw, 1.5rem); max-width: 560px; margin: 0; }}
.credit {{ font-size: .7rem; color: {MUTED}; margin-top: auto; }}
.credit a {{ color: inherit; }}
</style>"""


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
    return st.container(key=f"card_{key}")


def style(fig, height, **layout):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font={"family": "Outfit, sans-serif", "size": 14, "weight": 500, "color": TEXT},
                      margin={"l": 8, "r": 56, "t": 40, "b": 8},
                      legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0}, **layout)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True, fixedrange=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True, fixedrange=True)
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def ratings_chart(df, player, name, comp):
    fig = go.Figure()
    for label, row, color in [(name, player, BRIGHT), (comp["name"], comp, DIM)]:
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
                               marker={"size": 8, "color": MID, "opacity": 0.55},
                               hovertemplate="%{text}<br>Age %{x:.1f}<br>%{y:,.0f} yards<extra></extra>"))
    if player["broke_out"]:
        fig.add_scatter(x=[player["breakout_age"]], y=[projection], mode="markers", name=name,
                        marker={"size": 24, "color": TEXT, "symbol": "star",
                                "line": {"color": DEEP, "width": 2}})
    fig.update_xaxes(title="Breakout age")
    fig.update_yaxes(title="3-year NFL yards")
    style(fig, 400)


def outcomes_chart(comps, projection):
    d = comps.sort_values("nfl_yards_3yr")
    labels = d["name"] + " " + d["draft_year"].astype(int).astype(str)
    hit = d["nfl_yards_3yr"] >= HIT_YARDS
    text = [f"{y:,.0f} hit" if h else f"{y:,.0f}" for y, h in zip(d["nfl_yards_3yr"], hit)]
    fig = go.Figure(go.Bar(y=labels, x=d["nfl_yards_3yr"], orientation="h", text=text,
                           marker_color=np.where(hit, BRIGHT, DIM), textposition="outside",
                           cliponaxis=False))
    fig.add_vline(x=projection, line_color=TEXT, line_width=2, line_dash="dash",
                  annotation_text="Projection", annotation_position="top")
    fig.update_xaxes(title="Yards, first 3 seasons")
    style(fig, 520, bargap=0.3, barcornerradius=8)


def ring(label, share):
    return (f'<div class="tile"><span>{label}</span><div class="ring" style="background:'
            f'conic-gradient({MID} {share:.0%}, {GRID} 0)"><b>{share:.0%}</b></div></div>')


def verdict(odds, base):
    if odds >= 1.75 * base:
        return "Act now: put him at the top of your film list."
    if odds >= base:
        return "Review soon: his profile is above average."
    return "No rush: his profile is below average."


def report(df, player, name, use_pick, pool):
    ridge, logit, features, r2 = fit_models(use_pick)
    X = pd.DataFrame([player])[features]
    yards = max(ridge.predict(X)[0], 0)
    odds = logit.predict_proba(X)[0, 1]
    base = (df["nfl_yards_3yr"] >= HIT_YARDS).mean()
    comps = comparisons(pool, player, use_pick, k=12)
    top = comps.iloc[0]

    st.html(f'<div class="match"><small>{escape(name)} is most like</small><mark>{escape(top["name"])}</mark></div>'
            f'<div class="verdict">{verdict(odds, base)}</div>')
    st.html('<div class="tiles"><div class="tile"><span>3-year NFL yards</span>'
            f'<div class="big">{yards:,.0f}</div></div>'
            + ring(f"Chance of {HIT_YARDS:,}+ yards", odds)
            + ring("Profile match", top["match"] / 100)
            + ring("Dominator rating", player["best_dominator"])
            + "</div>")

    with card("caveat"):
        st.html('<blockquote class="quote">Use this alongside film study, not instead of it.</blockquote>')
        st.write(f"The average drafted receiver has a {base:.0%} chance of reaching {HIT_YARDS:,} yards. "
                 f"This model explains about {max(r2, 0):.0%} of the differences between players.")
        with st.expander("How the dominator rating works"):
            st.html("<pre><code>dominator = (yards / team_yards + TDs / team_TDs) / 2\n"
                    f"breakout  = first season at {BREAKOUT:.2f} or higher</code></pre>")

    with card("ratings"):
        st.subheader("Head to head")
        ratings_chart(df, player, name, top)
    with card("landscape"):
        st.subheader("Breakout age and NFL yards")
        landscape_chart(df, player, name, yards)
    with card("outcomes"):
        hits = int((comps["nfl_yards_3yr"] >= HIT_YARDS).sum())
        st.subheader(f"{hits} of the {len(comps)} closest matches reached {HIT_YARDS:,} yards")
        outcomes_chart(comps, yards)


def prospect_form():
    a, b = st.columns(2, gap="medium")
    with a, card("player"):
        st.subheader("Player")
        name = st.text_input("Name", "My Prospect")
        birth = st.date_input("Birth date", date(2005, 1, 1), min_value=date(1990, 1, 1))
        feet = st.number_input("Height (feet)", 5, 6, 6)
        inches = st.number_input("Height (inches)", 0, 11, 1)
        weight = st.number_input("Weight (pounds)", 150, 270, 200)
    with b, card("season"):
        st.subheader("Best season")
        yards = st.number_input("Receiving yards", 0, 2500, 900)
        tds = st.number_input("Receiving TDs", 0, 30, 8)
        team_yards = st.number_input("Team passing yards", 1, 7000, 3000)
        team_tds = st.number_input("Team passing TDs", 1, 70, 25)
    dominator = min((yards / team_yards + tds / team_tds) / 2, 1.0)
    broke_out = dominator >= BREAKOUT
    age = 23.0
    with b, card("breakout"):
        st.subheader("Breakout and draft")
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


@st.cache_data
def local_photo(path, modified):
    image = Image.open(path).convert("RGB")
    image.thumbnail((2000, 2000))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def home():
    path = Path(__file__).with_name("hero.jpg")
    if path.exists():
        url, credit = local_photo(str(path), path.stat().st_mtime), escape(OWN_PHOTO_CREDIT)
    else:
        url = PHOTO_URL
        credit = f'Photo: Lumen Field, via <a href="{PHOTO_PAGE}">Wikimedia Commons</a>'
    st.html(home_css(url))
    with st.container(key="hero"):
        st.html('<div class="hero"><h1>Find your next <mark>WR1</mark></h1></div>')
        st.html('<div class="hero"><p>Enter a college receiver and see which NFL player his profile matches.</p></div>')
        st.button("See your prospect's NFL match", type="primary", on_click=go_to, args=("scout",))
    if credit:
        st.html(f'<div class="credit">{credit}</div>')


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
    st.html(THEME + CSS)
    if st.session_state.get("page") == "scout":
        scout()
    else:
        home()


main()
