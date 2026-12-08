"""SentiBot web app.  Run with:  streamlit run app/streamlit_app.py  (or `sentibot app`)."""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sentiscope.config import RESULTS_DIR  # noqa: E402
from sentiscope.models import emotions as E  # noqa: E402
from sentiscope.reader import ReadResult, read  # noqa: E402

# Polarity is a diverging encoding: blue <-> red poles with a gray midpoint.
POSITIVE, NEGATIVE, NEUTRAL_C, INK = "#257de0", "#ec4647", "#9c9c9c", "#666666"
POLARITY_COLOR = {1: POSITIVE, -1: NEGATIVE, 0: NEUTRAL_C}
POLARITY_NAME = {1: "Positive emotion", -1: "Negative emotion", 0: "Ambiguous or neutral"}
BAND_COLOR = {"very negative": "#c9302f", "negative": "#f08a8a", "neutral / mixed": "#cfcfcf",
              "positive": "#84b9f3", "very positive": "#1b64be"}

ASSETS = Path(__file__).resolve().parent / "assets"
LOGO_SVG = ASSETS / "sentibot.svg"      # the robot beside the title
LOGO_PNG = ASSETS / "sentibot.png"      # the same robot as the browser-tab icon

st.set_page_config(page_title="SentiBot", page_icon=str(LOGO_PNG) if LOGO_PNG.exists() else "🤖",
                   layout="wide", initial_sidebar_state="collapsed")


def style(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), bargap=0.25,
                      legend=dict(orientation="h", y=1.08, x=0), hoverlabel=dict(namelength=-1))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", zeroline=False)
    return fig


def fig_bottom_legend(fig: go.Figure, height: int, y: float = -0.22) -> go.Figure:
    fig = style(fig, height)
    fig.update_layout(legend=dict(orientation="h", y=y, x=0, yanchor="top"), margin=dict(t=10, b=10))
    return fig


def load_json(name: str) -> dict | None:
    path = RESULTS_DIR / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


# ---------------------------------------------------------------- sentiment reader

SOURCE_LABEL = {"reddit": "Reddit", "bluesky": "Bluesky", "hackernews": "Hacker News",
                "news": "news headlines", "x": "X"}


def get_label(source: str) -> str:
    return SOURCE_LABEL.get(source, source)


def emotion_chart(summary: dict) -> go.Figure:
    counts = summary["emotion"]["expressed_counts"]
    items = list(counts.items())[:14][::-1]
    fig = go.Figure()
    for pol in (1, -1, 0):
        rows = [(k, v) for k, v in items if E.polarity_of(k) == pol]
        if rows:
            fig.add_bar(y=[k for k, _ in rows], x=[v for _, v in rows], orientation="h",
                        name=POLARITY_NAME[pol], marker_color=POLARITY_COLOR[pol],
                        text=[v for _, v in rows], textposition="outside",
                        hovertemplate="%{y}: %{x} posts<extra></extra>")
    fig.update_layout(barmode="stack", yaxis=dict(categoryorder="array", categoryarray=[k for k, _ in items]),
                      xaxis_title=f"Posts expressing the emotion (probability ≥ {summary['emotion']['express_threshold']})",
                      legend=dict(orientation="h", y=-0.22, x=0))
    return fig_bottom_legend(fig, 440)


def valence_chart(frame: pd.DataFrame, summary: dict) -> go.Figure:
    v, o = summary["valence"], summary["outliers"]
    fig = go.Figure()
    fig.add_histogram(x=frame["valence"], xbins=dict(start=-1, end=1, size=0.1),
                      marker_color="#84b9f3", marker_line=dict(color="white", width=1),
                      hovertemplate="valence %{x}: %{y} posts<extra></extra>", name="Posts")
    for value, label, dash in ((v["median"], "median", "solid"), (v["mean"], "mean", "dash")):
        fig.add_vline(x=value, line=dict(color="#191919", width=2, dash=dash),
                      annotation_text=f"{label} {value:+.2f}",
                      annotation_position="top left" if label == "median" else "top right")
    for fence in o["tukey_fences"]:
        if -1 < fence < 1:
            fig.add_vline(x=fence, line=dict(color=INK, width=1, dash="dot"))
    fig.update_layout(showlegend=False, xaxis_title="Valence (−1 negative … +1 positive)",
                      yaxis_title="Posts", xaxis_range=[-1.02, 1.02])
    return style(fig, 420)


def band_chart(summary: dict) -> go.Figure:
    shares = summary["valence"]["band_shares"]
    fig = go.Figure()
    for band in E.BANDS:
        fig.add_bar(x=[shares[band]], y=["All posts"], orientation="h", name=band,
                    marker_color=BAND_COLOR[band], marker_line=dict(color="white", width=2),
                    text=f"{shares[band]:.0%}" if shares[band] >= 0.05 else "", textposition="inside",
                    hovertemplate=f"{band}: %{{x:.1%}}<extra></extra>")
    fig.update_layout(barmode="stack", xaxis=dict(tickformat=".0%", range=[0, 1]), yaxis=dict(visible=False),
                      legend=dict(traceorder="normal"))
    return fig_bottom_legend(fig, 170, y=-0.55)


def timeline_chart(summary: dict) -> go.Figure | None:
    tl = [d for d in summary.get("timeline", []) if d["n"] >= 3]
    if len(tl) < 3:
        return None
    fig = go.Figure()
    fig.add_scatter(x=[d["day"] for d in tl], y=[d["mean_valence"] for d in tl], mode="lines+markers",
                    line=dict(color=POSITIVE, width=2), marker=dict(size=8),
                    customdata=[d["n"] for d in tl],
                    hovertemplate="%{x}<br>mean valence %{y:+.2f}<br>%{customdata} posts<extra></extra>")
    fig.add_hline(y=0, line=dict(color=INK, width=1))
    fig.update_layout(showlegend=False, yaxis_title="Mean valence (days with 3+ posts)")
    return style(fig, 280)


def post_table(result: ReadResult, indices: list[int]) -> pd.DataFrame:
    cols = ["source", "community", "top_emotion", "valence", "score", "text", "url"]
    return result.frame.iloc[indices][cols].rename(columns={"top_emotion": "emotion", "score": "upvotes"})


def show_posts(result: ReadResult, indices: list[int], key: str) -> None:
    if not indices:
        st.caption("None in this sample.")
        return
    st.dataframe(post_table(result, indices), hide_index=True, use_container_width=True, key=key,
                 column_config={"url": st.column_config.LinkColumn("link", display_text="open"),
                                "valence": st.column_config.NumberColumn(format="%+.2f"),
                                "text": st.column_config.TextColumn(width="large")})


def render_read(result: ReadResult) -> None:
    s = result.summary
    if not s.get("n"):
        st.warning("No usable posts were found for that query. Try a broader term or more sources.")
        for note in result.notes:
            st.caption(note)
        return
    v, e, o, ps = s["valence"], s["emotion"], s["outliers"], s["polarity_shares"]
    st.subheader(f"“{result.query}”: {s['verdict']}")
    period = s.get("period")
    where = ", ".join(f"{get_label(k)} ({n})" for k, n in s["by_source_counts"].items())
    when = f", posted {period['from']} to {period['to']}" if period else ""
    st.write(f"{ps['negative']:.0%} of posts are negative, {ps['positive']:.0%} positive and "
             f"{ps['neutral_or_mixed']:.0%} neutral or mixed, across {s['n']} posts.")
    st.caption(f"Read from {where}{when}.")
    a, b, c, d = st.columns(4)
    a.metric("Mode (most common emotion)", e["mode_excluding_neutral"],
             help=f"Expressed by {e['expressed_counts'][e['mode_excluding_neutral']]} of {s['n']} posts. "
                  f"{e['share_expressing_an_emotion']:.0%} of posts express some emotion; the rest read as "
                  "neutral statements.")
    b.metric("Median valence", f"{v['median']:+.2f}", help=f"The median post expresses: {e['median_post_emotion']}.")
    c.metric("Mean valence", f"{v['mean']:+.2f}",
             help=f"95% bootstrap interval {v['mean_ci95'][0]:+.2f} to {v['mean_ci95'][1]:+.2f}. "
                  f"Weighted by upvotes: {v['engagement_weighted_mean']:+.2f}.")
    d.metric("Outliers (mild / extreme)", f"{len(o['tukey_low']) + len(o['tukey_high'])} / "
             f"{len(o['extreme_low']) + len(o['extreme_high'])}",
             help="Posts beyond Tukey's inner (1.5 × IQR) and outer (3 × IQR) fences on valence.")
    st.plotly_chart(band_chart(s), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown("**Which emotions come up**")
        st.plotly_chart(emotion_chart(s), use_container_width=True)
    with right:
        st.markdown("**How positive or negative each post is**")
        st.plotly_chart(valence_chart(result.frame, s), use_container_width=True)
        st.caption("Solid line: median. Dashed: mean. Dotted: Tukey inner fences; posts beyond them are outliers.")

    if "stance" in s:
        stn = s["stance"]
        sh = stn["shares"]
        st.markdown(f"**Stance toward “{stn['target']}”** (scored on {stn['n']} posts): "
                    f"{sh.get('favor', 0):.0%} in favor, {sh.get('against', 0):.0%} against, "
                    f"{sh.get('neither', 0):.0%} take no side. Net {stn['net']:+.2f}.")

    tl = timeline_chart(s)
    if tl is not None:
        st.markdown("**Over time**")
        st.plotly_chart(tl, use_container_width=True)

    st.markdown("**By source**")
    by = pd.DataFrame(s["by_source"]).T.rename(columns={
        "n": "posts", "mean_valence": "mean valence", "median_valence": "median valence",
        "mode_emotion": "mode emotion", "share_negative": "negative", "share_positive": "positive"})
    st.dataframe(by, use_container_width=True, column_config={
        "mean valence": st.column_config.NumberColumn(format="%+.2f"),
        "median valence": st.column_config.NumberColumn(format="%+.2f"),
        "negative": st.column_config.NumberColumn(format="percent"),
        "positive": st.column_config.NumberColumn(format="percent")})

    st.markdown("**Outliers**")
    st.caption(f"Tukey inner fences {o['tukey_fences'][0]:+.2f} to {o['tukey_fences'][1]:+.2f}; "
               f"outer fences {o['outer_fences'][0]:+.2f} to {o['outer_fences'][1]:+.2f}. "
               f"{o['share_outside_inner_fences']:.0%} of posts fall outside the inner fences.")
    t1, t2, t3, t4 = st.tabs(["Unusually negative", "Unusually positive", "Rare emotions", "Median post"])
    with t1:
        show_posts(result, (o["extreme_low"] or o["tukey_low"] or o["most_negative"])[:15], "neg")
    with t2:
        show_posts(result, (o["extreme_high"] or o["tukey_high"] or o["most_positive"])[:15], "pos")
    with t3:
        rare = [i for r in o["rare_emotions"] for i in r["indices"]]
        show_posts(result, rare[:15], "rare")
    with t4:
        show_posts(result, [s["median_post_index"]], "median")

    with st.expander("All posts and downloads"):
        cols = ["source", "community", "created_at", "emotions", "top_emotion", "valence", "vader", "score", "text", "url"]
        cols += [c for c in ("stance", "stance_score") if c in result.frame]
        st.dataframe(result.frame[cols], hide_index=True, use_container_width=True)
        st.download_button("Download posts (CSV)", result.frame.to_csv(index=False),
                           file_name="sentibot_posts.csv", mime="text/csv")
        st.download_button("Download summary (JSON)", json.dumps(result.to_json(), indent=2, default=str),
                           file_name="sentibot_summary.json", mime="application/json")
    with st.expander("Data notes"):
        st.write(f"Fetched per source: {result.fetched}. Removed before analysis: {result.dropped}. "
                 f"Lexicon baseline (VADER) mean {s['baseline']['vader_mean']:+.2f}; it agrees with the "
                 f"emotion model on direction for "
                 f"{(s['baseline']['sign_agreement_when_both_take_a_side'] or 0):.0%} of the "
                 f"{s['baseline']['n_both_take_a_side']} posts where both take a side.")
        for note in result.notes:
            st.caption(note)
        st.caption("Posts come from people who chose to post on these platforms; they are not a "
                   "representative sample of the public.")


def reader_tab() -> None:
    # The user types a phrase and nothing else. Which sources to read, how many
    # posts and over what period are decided in the backend (reader.auto_plan).
    with st.form("query"):
        query = st.text_input("Word or sentence", placeholder="mamdani   ·   AI   ·   electric cars")
        go_btn = st.form_submit_button("Read sentiment", type="primary")
    if go_btn and query.strip():
        # Live status: the label shows what is happening right now, and each
        # finished step is ticked off underneath it.
        status = st.status("Getting started…", expanded=True)
        bar = status.progress(0.0)

        def on_progress(message: str, fraction: float, done: bool = False) -> None:
            bar.progress(min(max(fraction, 0.0), 1.0))
            if done:
                if message != "Done":
                    status.write(f"✓ {message}")
            else:
                status.update(label=message, expanded=True)

        result = read(query.strip(), progress=on_progress)
        bar.empty()
        n_posts = result.summary.get("n", 0)
        status.update(label=f"Read {n_posts} posts in {result.seconds:.0f} seconds", state="complete",
                      expanded=False)
        st.session_state["result"] = result
    if "result" in st.session_state:
        render_read(st.session_state["result"])
    else:
        st.info("Type a word or a sentence and press **Read sentiment**. SentiBot picks the sources and "
                "the sample for you. The first run downloads the emotion model (about 500 MB) and takes "
                "a minute; later runs are faster.")


# ---------------------------------------------------------------- research tabs

def election_tab() -> None:
    res = load_json("election")
    if not res:
        st.info("No election results yet. Run `sentibot election collect` then `sentibot election run`.")
        return
    d = res["data"]
    st.write(f"{d['races_in_table']} races in the table; news collected for {d['races_with_news_collected']} "
             f"({d['headline_candidate_pairs']} headline-candidate pairs); Reddit collected for "
             f"{d['races_with_reddit_collected']} ({d['reddit_comments']} comments). Election results are provisional.")
    rows = [{"method": k.replace("_", " "), **{m: v.get(m) for m in ("n", "accuracy", "balanced_accuracy", "macro_f1")}}
            for k, v in res["sign_rule"].items()]
    st.markdown("**Winner prediction: higher mean sentiment wins**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    rows = []
    for name, m in res["cross_validated_models"].items():
        if "winner" in m:
            rows.append({"model": name.replace("_", " "), "races": m["winner"]["n"],
                         "accuracy": m["winner"]["accuracy"], "balanced accuracy": m["winner"]["balanced_accuracy"],
                         "macro-F1": m["winner"]["macro_f1"], "margin MAE": m["margin"]["mae"],
                         "margin RMSE": m["margin"]["rmse"], "margin r": m["margin"]["pearson_r"]})
    if rows:
        st.markdown("**Five-fold cross-validated models**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    feats = RESULTS_DIR / "election" / "race_features.csv"
    if feats.exists():
        f = pd.read_csv(feats)
        f = f[f.get("news_n", 0) >= d["min_mentions_per_race"]] if "news_n" in f else f.iloc[0:0]
        if len(f):
            fig = go.Figure()
            for win, color, label in (("D", POSITIVE, "Democratic winner"), ("R", NEGATIVE, "Republican winner")):
                g = f[f["winner"] == win]
                fig.add_scatter(x=g["news_diff"], y=g["margin"], mode="markers+text", name=label,
                                text=g["race_id"], textposition="top center", textfont=dict(size=9),
                                marker=dict(size=9, color=color, line=dict(color="white", width=2)),
                                hovertemplate="%{text}<br>sentiment difference %{x:+.2f}<br>margin %{y:+.1f}<extra></extra>")
            fig.add_hline(y=0, line=dict(color=INK, width=1))
            fig.add_vline(x=0, line=dict(color=INK, width=1, dash="dot"))
            fig.update_layout(xaxis_title="Candidate news-sentiment difference (D − R)",
                              yaxis_title="Vote margin, D − R (points)")
            st.markdown("**News sentiment difference vs. vote margin**")
            st.plotly_chart(style(fig, 460), use_container_width=True)
    with st.expander("Sentiment versus swing, and full output"):
        st.json(res)


def framing_tab() -> None:
    res = load_json("framing")
    if not res:
        st.info("No framing results yet. Run `sentibot framing run` after collecting news.")
        return
    st.write(f"{res['headlines_in_matched_races']} headlines about {res['races']} races covered by two or more outlets.")
    dist = pd.DataFrame(res["distribution"]).T.fillna(0)
    top = dist.sum().sort_values(ascending=False).head(8).index
    fig = go.Figure(go.Heatmap(z=dist[top].values, x=list(top), y=list(dist.index), colorscale="Blues",
                               text=[[f"{v:.0%}" for v in row] for row in dist[top].values], texttemplate="%{text}",
                               hovertemplate="%{y} · %{x}: %{z:.1%}<extra></extra>", colorbar=dict(tickformat=".0%")))
    st.markdown("**Share of each outlet's headlines by primary frame**")
    st.plotly_chart(style(fig, 80 + 60 * len(dist)), use_container_width=True)
    if "chi_square" in res:
        c = res["chi_square"]
        st.write(f"Chi-square test of frame by outlet: χ² = {c['chi2']}, dof = {c['dof']}, p = {c['p_value']}, "
                 f"Cramér's V = {c['cramers_v']}.")
    with st.expander("Pairwise distances and full output"):
        st.json(res)


def market_tab() -> None:
    res = load_json("market")
    if not res:
        st.info("No market results yet. Run `sentibot market collect` then `sentibot market run`.")
        return
    d = res["data"]
    st.write(f"{d['comments_before_cutoff']} comments from {d['thread_days']} daily threads "
             f"({d['date_range'][0]} to {d['date_range'][1]}); {d['comments_naming_a_ticker']} name a ticker. "
             f"Test period: {res['split']['test'][0]} to {res['split']['test'][1]} ({res['split']['test'][2]} days).")
    info = res.get("signal_information", {})
    if info.get("mean_daily_rank_ic") is not None:
        st.write(f"Does sentiment rank next-day returns? Mean daily rank correlation {info['mean_daily_rank_ic']:+.3f} "
                 f"(t = {info['ic_t_stat']}, {info['ic_days']} days). Values near zero mean no detectable signal.")
    rows = [{"strategy": k.replace("_", " "), **{m: v.get(m) for m in
             ("days", "active_days", "cumulative_return", "sharpe_annualized", "max_drawdown", "hit_rate")}}
            for k, v in res["test_metrics"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={"cumulative_return": st.column_config.NumberColumn(format="percent"),
                                "max_drawdown": st.column_config.NumberColumn(format="percent")})
    colors = {"rule": "#257de0", "model": "#f47230", "model+election": "#00b894", "buy_and_hold": "#666666"}
    fig = go.Figure()
    for name, series in res["daily_test_returns"].items():
        s = pd.Series(series).sort_index()
        fig.add_scatter(x=list(s.index), y=((1 + s).cumprod() - 1).values, mode="lines", name=name.replace("_", " "),
                        line=dict(width=2, color=colors.get(name), dash="dot" if name == "buy_and_hold" else "solid"),
                        hovertemplate="%{x}: %{y:+.1%}<extra>" + name.replace("_", " ") + "</extra>")
    fig.update_layout(yaxis=dict(tickformat="+.0%"), yaxis_title="Cumulative return over the test period")
    st.plotly_chart(style(fig, 380), use_container_width=True)
    st.caption("Simulated results before trading costs. Not live trades and not investment advice.")
    with st.expander("Chosen parameters and full output"):
        st.json({k: v for k, v in res.items() if k != "daily_test_returns"})


def header() -> None:
    """Robot logo and the name, side by side."""
    if not LOGO_SVG.exists():
        st.title("SentiBot")
        return
    logo = base64.b64encode(LOGO_SVG.read_bytes()).decode()
    st.markdown(
        '<div style="display:flex;align-items:center;gap:16px;margin:0 0 4px 0">'
        f'<img src="data:image/svg+xml;base64,{logo}" width="72" height="72" '
        'alt="SentiBot logo: a smiling blue robot">'
        '<h1 style="margin:0;padding:0">SentiBot</h1></div>',
        unsafe_allow_html=True)


header()
st.caption("A general emotion reader for public discourse.")
tab_read, tab_election, tab_framing, tab_market = st.tabs(
    ["Sentiment reader", "Election", "Media framing", "Market signal"])
with tab_read:
    reader_tab()
with tab_election:
    election_tab()
with tab_framing:
    framing_tab()
with tab_market:
    market_tab()
