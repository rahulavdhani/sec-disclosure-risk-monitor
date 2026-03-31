"""
app.py  ─  SEC Disclosure Risk Monitor
=======================================
Advanced Streamlit dashboard visualising Loughran-McDonald sentiment signals
and SBERT semantic similarity from 10-K / 10-Q MD&A filings.

Run:
    streamlit run app.py

Requires:
    pip install streamlit pandas matplotlib seaborn plotly scipy
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from scipy.stats import pearsonr

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SEC Disclosure Risk Monitor",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Google Fonts ── */
  @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

  /* ── Root palette ── */
  :root {
    --bg:          #0d1117;
    --surface:     #161b22;
    --surface2:    #1c2128;
    --border:      #30363d;
    --accent:      #e85d04;
    --accent2:     #f48c06;
    --accent-low:  rgba(232,93,4,0.12);
    --text:        #e6edf3;
    --muted:       #8b949e;
    --green:       #3fb950;
    --red:         #f85149;
    --yellow:      #d29922;
    --blue:        #388bfd;
  }

  /* ── Global reset ── */
  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
  }

  /* ── Hide default Streamlit chrome ── */
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding: 2rem 2.5rem 4rem !important; max-width: 1400px; }

  /* ── Custom header ── */
  .dash-header {
    border-bottom: 1px solid var(--border);
    padding-bottom: 1.4rem;
    margin-bottom: 2rem;
  }
  .dash-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.1rem;
    font-weight: 400;
    letter-spacing: -0.02em;
    color: var(--text);
    margin: 0;
  }
  .dash-title span { color: var(--accent); }
  .dash-sub {
    font-size: 0.85rem;
    color: var(--muted);
    margin-top: 0.3rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }
  .pill {
    display: inline-block;
    background: var(--accent-low);
    border: 1px solid var(--accent);
    color: var(--accent2);
    border-radius: 20px;
    font-size: 0.72rem;
    padding: 2px 10px;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.05em;
    margin-left: 8px;
    vertical-align: middle;
  }

  /* ── Metric cards ── */
  .metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    position: relative;
    overflow: hidden;
  }
  .metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: var(--accent);
    border-radius: 3px 0 0 3px;
  }
  .metric-card.green::before  { background: var(--green); }
  .metric-card.yellow::before { background: var(--yellow); }
  .metric-card.blue::before   { background: var(--blue); }
  .metric-card.red::before    { background: var(--red); }
  .metric-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--muted);
    margin-bottom: 0.4rem;
  }
  .metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.9rem;
    font-weight: 600;
    color: var(--text);
    line-height: 1;
  }
  .metric-delta {
    font-size: 0.75rem;
    color: var(--muted);
    margin-top: 0.3rem;
  }
  .metric-delta.up   { color: var(--red); }
  .metric-delta.down { color: var(--green); }

  /* ── Section headings ── */
  .section-head {
    font-family: 'DM Serif Display', serif;
    font-size: 1.15rem;
    font-weight: 400;
    color: var(--text);
    margin: 0 0 0.2rem 0;
    letter-spacing: -0.01em;
  }
  .section-sub {
    font-size: 0.75rem;
    color: var(--muted);
    margin-bottom: 1rem;
  }

  /* ── Alert banners ── */
  .alert-banner {
    background: rgba(248,81,73,0.08);
    border: 1px solid rgba(248,81,73,0.3);
    border-left: 3px solid var(--red);
    border-radius: 6px;
    padding: 0.8rem 1rem;
    font-size: 0.82rem;
    color: var(--text);
    margin-bottom: 0.6rem;
  }
  .alert-banner strong {
    font-family: 'JetBrains Mono', monospace;
    color: var(--red);
  }

  /* ── Table styling ── */
  .stDataFrame { border-radius: 8px; overflow: hidden; }
  .stDataFrame thead th {
    background: var(--surface2) !important;
    color: var(--muted) !important;
    font-size: 0.72rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
  }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
  }
  section[data-testid="stSidebar"] .block-container { padding: 1.5rem 1rem; }
  .sidebar-label {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--muted);
    margin-bottom: 0.4rem;
  }

  /* ── Divider ── */
  hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }

  /* ── Tooltip badges ── */
  .badge {
    display: inline-block;
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    padding: 1px 6px;
    margin-right: 4px;
  }
  .badge-red    { background: rgba(248,81,73,0.15);  color: var(--red); }
  .badge-green  { background: rgba(63,185,80,0.15);  color: var(--green); }
  .badge-yellow { background: rgba(210,153,34,0.15); color: var(--yellow); }
  .badge-blue   { background: rgba(56,139,253,0.15); color: var(--blue); }
  .badge-muted  { background: rgba(139,148,158,0.15); color: var(--muted); }

  /* ── Insight box ── */
  .insight-box {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    font-size: 0.82rem;
    line-height: 1.6;
    color: var(--text);
  }
  .insight-box .insight-label {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--accent2);
    margin-bottom: 0.4rem;
    font-family: 'JetBrains Mono', monospace;
  }
</style>
""", unsafe_allow_html=True)

# ── Plotly theme ─────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(22,27,34,0.6)",
    font=dict(family="DM Sans, sans-serif", color="#8b949e", size=11),
    xaxis=dict(gridcolor="#21262d", linecolor="#30363d", tickcolor="#30363d"),
    yaxis=dict(gridcolor="#21262d", linecolor="#30363d", tickcolor="#30363d"),
    margin=dict(l=10, r=10, t=30, b=10),
    hoverlabel=dict(
        bgcolor="#1c2128", font_color="#e6edf3",
        bordercolor="#30363d", font_size=12,
    ),
)

COLOR_SCALE = [
    [0.0,  "#161b22"],
    [0.25, "#1a3a4a"],
    [0.5,  "#1f6b8c"],
    [0.75, "#e85d04"],
    [1.0,  "#ffd60a"],
]

# ── Data loading ─────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent

@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    ano_path = DATA_DIR / "anomaly_scores_final.csv"
    sig_path = DATA_DIR / "signals_final.csv"
    for p in (ano_path, sig_path):
        if not p.exists():
            st.error(f"Required data file not found: `{p.name}`. "
                     "Ensure both CSVs are in the same directory as app.py.")
            st.stop()
    try:
        ano = pd.read_csv(ano_path)
        sig = pd.read_csv(sig_path)
    except Exception as exc:
        st.error(f"Failed to read CSV files: {exc}")
        st.stop()
    return ano, sig

ano_df, sig_df = load_data()

# Merge for unified view
merged = ano_df.merge(
    sig_df[["ticker", "semantic_similarity", "mda_words", "risk_words",
            "mda_neg", "mda_pos", "risk_neg", "risk_pos"]],
    on="ticker", how="left",
)
merged["semantic_similarity"] = merged["semantic_similarity"].fillna(0.0)

# Risk tier classification
def risk_tier(score: float) -> str:
    if score >= 2.5:  return "CRITICAL"
    if score >= 1.5:  return "HIGH"
    if score >= 0.8:  return "ELEVATED"
    return "NORMAL"

merged["risk_tier"] = merged["anomaly_score"].apply(risk_tier)

TIER_COLOR = {"CRITICAL": "#f85149", "HIGH": "#d29922", "ELEVATED": "#388bfd", "NORMAL": "#3fb950"}
TIER_BADGE = {
    "CRITICAL": "badge-red", "HIGH": "badge-yellow",
    "ELEVATED": "badge-blue", "NORMAL": "badge-green"
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="sidebar-label">Research Context</p>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.78rem; color:#8b949e; line-height:1.6; margin-bottom:1.2rem;">
    This dashboard supports research on <em>narrative inconsistency</em> as a proxy
    for disclosure risk in SEC 10-K/Q filings, submitted to <strong style="color:#e6edf3;">MDPI FinTech</strong>.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p class="sidebar-label">Filters</p>', unsafe_allow_html=True)

    tiers = st.multiselect(
        "Risk Tier",
        options=["CRITICAL", "HIGH", "ELEVATED", "NORMAL"],
        default=["CRITICAL", "HIGH", "ELEVATED", "NORMAL"],
    )

    score_range = st.slider(
        "Anomaly Score Range",
        float(merged["anomaly_score"].min()),
        float(merged["anomaly_score"].max()),
        (float(merged["anomaly_score"].min()), float(merged["anomaly_score"].max())),
        step=0.05,
        format="%.2f",
    )

    st.markdown("---")
    st.markdown('<p class="sidebar-label">Display</p>', unsafe_allow_html=True)
    show_raw = st.checkbox("Show raw signal values", value=False)
    show_methodology = st.checkbox("Show methodology notes", value=False)

    st.markdown("---")
    st.markdown('<p class="sidebar-label">Pipeline Sync</p>', unsafe_allow_html=True)
    if st.button("🔄 Force Refresh Data"):
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.markdown(f"""
    <div style="font-size:0.7rem; color:#484f58; line-height:1.7;">
    <strong style="color:#8b949e;">Sample</strong> — {len(merged)} S&P 500 filings<br>
    <strong style="color:#8b949e;">Period</strong> — Oct–Dec 2025<br>
    <strong style="color:#8b949e;">Engine</strong> — LM Lexicon + SBERT<br>
    <strong style="color:#8b949e;">Model</strong> — all-MiniLM-L6-v2
    </div>
    """, unsafe_allow_html=True)

# ── Apply filters ─────────────────────────────────────────────────────────────
filtered = merged[
    (merged["risk_tier"].isin(tiers)) &
    (merged["anomaly_score"] >= score_range[0]) &
    (merged["anomaly_score"] <= score_range[1])
].copy()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="dash-header">
  <h1 class="dash-title">
    SEC Disclosure <span>Risk</span> Monitor
    <span class="pill">RESEARCH BUILD</span>
  </h1>
  <p class="dash-sub">Linguistic Anomaly Detection in 10-K / 10-Q Filings · Loughran-McDonald + SBERT</p>
</div>
""", unsafe_allow_html=True)

# ── KPI Row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)

critical_n   = int((merged["risk_tier"] == "CRITICAL").sum())
high_n       = int((merged["risk_tier"] == "HIGH").sum())
avg_score    = merged["anomaly_score"].mean()
max_gap      = merged["tone_gap"].abs().max()
avg_sem      = merged["semantic_similarity"].mean()

with k1:
    st.markdown(f"""
    <div class="metric-card red">
      <div class="metric-label">Critical Anomalies</div>
      <div class="metric-value">{critical_n}</div>
      <div class="metric-delta up">↑ flagged for review</div>
    </div>""", unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="metric-card yellow">
      <div class="metric-label">High Risk Filings</div>
      <div class="metric-value">{high_n}</div>
      <div class="metric-delta up">elevated tone divergence</div>
    </div>""", unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">Mean Anomaly Score</div>
      <div class="metric-value">{avg_score:.3f}</div>
      <div class="metric-delta">composite z-score</div>
    </div>""", unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class="metric-card yellow">
      <div class="metric-label">Max Tone Divergence</div>
      <div class="metric-value">{max_gap:.4f}</div>
      <div class="metric-delta">Gap between Risk & MD&A sentiment</div>
    </div>""", unsafe_allow_html=True)

with k5:
    st.markdown(f"""
    <div class="metric-card blue">
      <div class="metric-label">Mean Narrative Coherence</div>
      <div class="metric-value">{avg_sem:.3f}</div>
      <div class="metric-delta">SBERT semantic similarity</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Critical Alerts ───────────────────────────────────────────────────────────
critical_rows = merged[merged["risk_tier"] == "CRITICAL"].sort_values("anomaly_score", ascending=False)
if not critical_rows.empty:
    st.markdown('<p class="section-head">⚠ Critical Alerts</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Filings with anomaly scores exceeding the critical threshold (≥ 2.5σ)</p>', unsafe_allow_html=True)
    for _, row in critical_rows.iterrows():
        direction = "Risk section more pessimistic than MD&A" if row["tone_gap"] < 0 else "MD&A more optimistic than Risk section"
        st.markdown(f"""
        <div class="alert-banner">
          <strong>{row['ticker']}</strong> &nbsp;·&nbsp; {row['filename'].split('_',1)[1].replace('.html','')}
          &nbsp;&nbsp;
          Anomaly score <strong>{row['anomaly_score']:.3f}</strong>
          &nbsp;·&nbsp; Tone gap <strong>{row['tone_gap']:+.5f}</strong>
          &nbsp;·&nbsp; <span style="color:#8b949e;">{direction}</span>
        </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

# ── Row 1: Scatter + Ranked Bar ───────────────────────────────────────────────
col_scatter, col_bar = st.columns([3, 2], gap="large")

with col_scatter:
    st.markdown('<p class="section-head">Disclosure Risk Map</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Tone Gap vs Total Uncertainty — bubble size = anomaly score</p>', unsafe_allow_html=True)

    fig_scatter = go.Figure()

    for tier in ["NORMAL", "ELEVATED", "HIGH", "CRITICAL"]:
        sub = filtered[filtered["risk_tier"] == tier]
        if sub.empty:
            continue
        fig_scatter.add_trace(go.Scatter(
            x=sub["tone_gap"],
            y=sub["total_uncertainty"],
            mode="markers+text",
            name=tier,
            text=sub["ticker"],
            textposition="top center",
            textfont=dict(size=9, color="#e6edf3"),
            marker=dict(
                size=sub["anomaly_score"] * 14 + 8,
                color=TIER_COLOR[tier],
                opacity=0.82,
                line=dict(width=1, color="rgba(255,255,255,0.15)"),
            ),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Tone Divergence: %{x:+.4f}<br>"
                "Combined Uncertainty: %{y:.4f}<br>"
                "Anomaly Score: %{customdata[0]:.2f}σ<br>"
                "<extra></extra>"
            ),
            customdata=sub[["anomaly_score"]].values,
        ))

    # Mean crosshairs
    fig_scatter.add_hline(y=filtered["total_uncertainty"].mean(),
                          line_dash="dash", line_color="#30363d", line_width=1)
    fig_scatter.add_vline(x=filtered["tone_gap"].mean(),
                          line_dash="dash", line_color="#30363d", line_width=1)

    fig_scatter.update_layout(
        **PLOTLY_LAYOUT,
        height=380,
        legend=dict(
            orientation="h", y=-0.12, x=0,
            font=dict(size=10, color="#8b949e"),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis_title="Tone Gap (Risk − MDA net sentiment)",
        yaxis_title="Total Uncertainty Frequency",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_bar:
    st.markdown('<p class="section-head">Anomaly Rankings</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">All filings sorted by composite score</p>', unsafe_allow_html=True)

    ranked = filtered.sort_values("anomaly_score", ascending=True)
    bar_colors = [TIER_COLOR[t] for t in ranked["risk_tier"]]

    fig_bar = go.Figure(go.Bar(
        x=ranked["anomaly_score"],
        y=ranked["ticker"],
        orientation="h",
        marker=dict(color=bar_colors, opacity=0.85),
        hovertemplate="<b>%{y}</b><br>Score: %{x:.3f}<extra></extra>",
    ))
    fig_bar.update_layout(**PLOTLY_LAYOUT, height=380, xaxis_title="Anomaly Score")
    fig_bar.update_yaxes(gridcolor="#21262d", tickfont=dict(family="JetBrains Mono", size=10, color="#e6edf3"))
    st.plotly_chart(fig_bar, use_container_width=True)

# ── Row 2: Sentiment Decomposition + Semantic Similarity ──────────────────────
col_sent, col_sem = st.columns([3, 2], gap="large")

with col_sent:
    st.markdown('<p class="section-head">Sentiment Decomposition</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Risk Factor vs MD&A net sentiment — divergence signals tone gap</p>', unsafe_allow_html=True)

    top_n = filtered.sort_values("anomaly_score", ascending=False).head(15)
    cats  = top_n["ticker"].tolist()

    fig_sent = go.Figure()
    fig_sent.add_trace(go.Bar(
        name="Risk Factor net sentiment",
        x=cats, y=top_n["risk_net"],
        marker_color="#f85149", opacity=0.85,
        hovertemplate="%{x}: %{y:.5f}<extra>Risk</extra>",
    ))
    fig_sent.add_trace(go.Bar(
        name="MD&A net sentiment",
        x=cats, y=top_n["mda_net"],
        marker_color="#3fb950", opacity=0.85,
        hovertemplate="%{x}: %{y:.5f}<extra>MD&A</extra>",
    ))
    fig_sent.add_trace(go.Scatter(
        name="Tone Gap",
        x=cats, y=top_n["tone_gap"],
        mode="markers+lines",
        marker=dict(color="#ffd60a", size=7, symbol="diamond"),
        line=dict(color="#ffd60a", width=1.5, dash="dot"),
        hovertemplate="%{x}: %{y:.5f}<extra>Gap</extra>",
    ))
    fig_sent.update_layout(
        **PLOTLY_LAYOUT,
        barmode="group",
        height=360,
        legend=dict(orientation="h", y=-0.14, font=dict(size=10, color="#8b949e"),
                    bgcolor="rgba(0,0,0,0)"),
        yaxis_title="Net Sentiment (LM)",
        xaxis_tickangle=-35,
    )
    st.plotly_chart(fig_sent, use_container_width=True)

with col_sem:
    st.markdown('<p class="section-head">Semantic Coherence</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">SBERT cosine similarity within MD&A — low = fragmented narrative</p>', unsafe_allow_html=True)

    sem_data = filtered.dropna(subset=["semantic_similarity"])
    sem_data = sem_data[sem_data["semantic_similarity"] > 0].sort_values(
        "semantic_similarity", ascending=True)

    sem_colors = sem_data["semantic_similarity"].apply(
        lambda v: "#f85149" if v < 0.25 else ("#d29922" if v < 0.35 else "#3fb950")
    )

    fig_sem = go.Figure(go.Bar(
        x=sem_data["semantic_similarity"],
        y=sem_data["ticker"],
        orientation="h",
        marker=dict(color=sem_colors, opacity=0.85),
        hovertemplate="<b>%{y}</b><br>Cosine sim: %{x:.4f}<extra></extra>",
    ))
    fig_sem.add_vline(x=sem_data["semantic_similarity"].mean(),
                      line_dash="dash", line_color="#8b949e", line_width=1,
                      annotation_text="mean", annotation_font_color="#8b949e",
                      annotation_font_size=9)
    fig_sem.update_layout(**PLOTLY_LAYOUT, height=360, xaxis_title="SBERT cosine similarity")
    fig_sem.update_yaxes(tickfont=dict(family="JetBrains Mono", size=10, color="#e6edf3"))
    st.plotly_chart(fig_sem, use_container_width=True)

# ── Row 3: Uncertainty Heatmap + Correlation ──────────────────────────────────
col_heat, col_corr = st.columns([2, 3], gap="large")

with col_heat:
    st.markdown('<p class="section-head">Uncertainty Heatmap</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Risk vs MD&A uncertainty frequency</p>', unsafe_allow_html=True)

    heat_data = filtered[["ticker","risk_unc","mda_unc"]].set_index("ticker")
    heat_data = heat_data.sort_values("risk_unc", ascending=False).head(20)

    fig_heat, ax_heat = plt.subplots(figsize=(4.5, 6))
    fig_heat.patch.set_facecolor("#161b22")
    ax_heat.set_facecolor("#161b22")

    sns.heatmap(
        heat_data * 1000,   # per-mille for readability
        ax=ax_heat,
        cmap=sns.color_palette(
            ["#161b22","#1a3a4a","#1f6b8c","#e85d04","#ffd60a"], as_cmap=True),
        annot=True, fmt=".2f", annot_kws={"size": 7, "color": "#e6edf3"},
        linewidths=0.5, linecolor="#0d1117",
        cbar_kws={"shrink": 0.6, "pad": 0.02},
    )
    ax_heat.set_xlabel("Section", color="#8b949e", fontsize=8, labelpad=6)
    ax_heat.set_ylabel("", color="#8b949e")
    ax_heat.tick_params(colors="#8b949e", labelsize=8)
    ax_heat.set_xticklabels(["Risk Unc. (‰)", "MD&A Unc. (‰)"],
                             color="#8b949e", fontsize=8)
    for spine in ax_heat.spines.values():
        spine.set_edgecolor("#30363d")
    cbar = ax_heat.collections[0].colorbar
    cbar.ax.tick_params(colors="#8b949e", labelsize=7)
    plt.tight_layout()
    st.pyplot(fig_heat)
    plt.close(fig_heat)

with col_corr:
    st.markdown('<p class="section-head">Signal Correlation Matrix</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Pearson r between all disclosure risk signals</p>', unsafe_allow_html=True)

    corr_cols = ["anomaly_score", "tone_gap", "total_uncertainty",
                 "semantic_similarity", "risk_unc", "mda_unc", "risk_net", "mda_net"]
    corr_labels = ["Anomaly", "Tone Gap", "Total Unc.", "Semantic Sim.",
                   "Risk Unc.", "MDA Unc.", "Risk Net", "MDA Net"]

    corr_data = filtered[corr_cols].dropna()
    corr_matrix = corr_data.corr()

    fig_corr = go.Figure(go.Heatmap(
        z=corr_matrix.values,
        x=corr_labels, y=corr_labels,
        colorscale=[
            [0.0,  "#f85149"],
            [0.5,  "#161b22"],
            [1.0,  "#3fb950"],
        ],
        zmin=-1, zmax=1,
        text=np.round(corr_matrix.values, 2),
        texttemplate="%{text}",
        textfont=dict(size=9, color="#e6edf3"),
        hovertemplate="%{x} × %{y}: %{z:.3f}<extra></extra>",
        colorbar=dict(
            tickfont=dict(size=9, color="#8b949e"),
            len=0.8, thickness=10,
        ),
    ))
    fig_corr.update_layout(**PLOTLY_LAYOUT, height=360)
    fig_corr.update_xaxes(tickangle=-40, tickfont=dict(size=9, color="#8b949e"))
    fig_corr.update_yaxes(tickfont=dict(size=9, color="#8b949e"))
    st.plotly_chart(fig_corr, use_container_width=True)

# ── Row 4: Filing-level Deep Dive ─────────────────────────────────────────────
st.markdown("---")
st.markdown('<p class="section-head">Filing Deep Dive</p>', unsafe_allow_html=True)
st.markdown('<p class="section-sub">Select a ticker to inspect its full signal profile</p>', unsafe_allow_html=True)

ticker_options = sorted(merged["ticker"].dropna().unique())
selected_ticker = st.selectbox("Select Ticker", ticker_options, label_visibility="collapsed")

if selected_ticker:
    row = merged[merged["ticker"] == selected_ticker].iloc[0]
    tier = row["risk_tier"]

    dd1, dd2, dd3, dd4 = st.columns(4)

    with dd1:
        st.markdown(f"""
        <div class="metric-card {'red' if tier == 'CRITICAL' else 'yellow' if tier == 'HIGH' else 'blue' if tier == 'ELEVATED' else 'green'}">
          <div class="metric-label">Risk Tier</div>
          <div class="metric-value" style="font-size:1.4rem; color:{TIER_COLOR[tier]};">{tier}</div>
          <div class="metric-delta">Score: {row['anomaly_score']:.4f}</div>
        </div>""", unsafe_allow_html=True)

    with dd2:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Tone Gap</div>
          <div class="metric-value" style="font-size:1.5rem;">{row['tone_gap']:+.5f}</div>
          <div class="metric-delta">Risk net: {row['risk_net']:+.5f} / MDA net: {row['mda_net']:+.5f}</div>
        </div>""", unsafe_allow_html=True)

    with dd3:
        st.markdown(f"""
        <div class="metric-card blue">
          <div class="metric-label">SBERT Similarity</div>
          <div class="metric-value" style="font-size:1.5rem;">{row['semantic_similarity']:.4f}</div>
          <div class="metric-delta">MD&A narrative coherence</div>
        </div>""", unsafe_allow_html=True)

    with dd4:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Uncertainty (avg)</div>
          <div class="metric-value" style="font-size:1.5rem;">{row['total_uncertainty']:.5f}</div>
          <div class="metric-delta">Risk: {row['risk_unc']:.5f} / MDA: {row['mda_unc']:.5f}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Radar chart
    radar_cols   = ["risk_unc","mda_unc","tone_gap","semantic_similarity","anomaly_score"]
    radar_labels = ["Risk Unc.", "MDA Unc.", "Tone Gap", "Semantic Sim.", "Anomaly Score"]

    # Normalise to [0,1] using full dataset min/max
    radar_vals = []
    for c in radar_cols:
        mn, mx = merged[c].min(), merged[c].max()
        radar_vals.append(float((row[c] - mn) / (mx - mn + 1e-9)))

    fig_radar = go.Figure(go.Scatterpolar(
        r=radar_vals + [radar_vals[0]],
        theta=radar_labels + [radar_labels[0]],
        fill="toself",
        fillcolor=f"rgba({','.join(str(int(c,16)) for c in [TIER_COLOR[tier][1:3],TIER_COLOR[tier][3:5],TIER_COLOR[tier][5:]])},0.15)",
        line=dict(color=TIER_COLOR[tier], width=2),
        hovertemplate="%{theta}: %{r:.3f} (normalised)<extra></extra>",
    ))
    fig_radar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        polar=dict(
            bgcolor="rgba(22,27,34,0.6)",
            radialaxis=dict(visible=True, gridcolor="#30363d", tickcolor="#30363d",
                            tickfont=dict(size=8, color="#8b949e"), range=[0, 1]),
            angularaxis=dict(gridcolor="#30363d", tickcolor="#30363d",
                             tickfont=dict(size=10, color="#e6edf3")),
        ),
        font=dict(family="DM Sans", color="#8b949e"),
        margin=dict(l=40, r=40, t=40, b=40),
        height=300,
        showlegend=False,
    )

    rc1, rc2 = st.columns([1, 2], gap="large")
    with rc1:
        st.plotly_chart(fig_radar, use_container_width=True)
    with rc2:
        filing_name = row["filename"].replace(".html","")
        direction   = "Risk section carries more negative sentiment than MD&A" if row["tone_gap"] < 0 \
                      else "MD&A carries more positive sentiment than Risk section"
        coherence   = "low narrative coherence (fragmented)" if row["semantic_similarity"] < 0.25 \
                      else "moderate coherence" if row["semantic_similarity"] < 0.35 else "high narrative coherence"
        
        st.markdown(f"""
        <div class="insight-box">
          <div class="insight-label">Analyst Executive Summary</div>
          <strong style="color:#e6edf3; font-size: 1.1rem;">{row['ticker']}</strong> — {filing_name}<br><br>
          This filing has been classified as <strong style="color:{TIER_COLOR[tier]};">{tier}</strong> risk, 
          flagged by a composite anomaly score of <strong>{row['anomaly_score']:.2f}σ</strong> above the mean.<br><br>
          <strong>Narrative Inconsistency:</strong> The measured tone gap of <strong>{row['tone_gap']:+.4f}</strong> reveals that the {direction.lower()}. 
          Furthermore, the SBERT coherence score of <strong>{row['semantic_similarity']:.4f}</strong> indicates {coherence}, suggesting potential shifts in management's internal narrative within the MD&A.<br><br>
          <hr style="margin: 0.8rem 0; border-color: #30363d;">
          <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.75rem;">
          <span style="color:#8b949e;">FWD-LOOKING UNCERTAINTY FREQ:</span> Risk: {row['risk_unc']*100:.2f}% | MD&A: {row['mda_unc']*100:.2f}%<br>
          <span style="color:#8b949e;">SECTION LENGTH (WORDS):</span> Risk: {int(row.get('risk_words', 0)):,} | MD&A: {int(row.get('mda_words', 0)):,}
          </div>
        </div>""", unsafe_allow_html=True)

# ── Methodology notes ──────────────────────────────────────────────────────────
if show_methodology:
    st.markdown("---")
    st.markdown('<p class="section-head">Methodology Notes</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="insight-box" style="line-height:1.8;">
      <div class="insight-label">Signal Definitions</div>
      <strong style="color:#e6edf3;">Tone Gap</strong> — Difference in LM net sentiment (positive − negative word frequency)
      between the Risk Factors section and the MD&A section. A positive gap indicates the MD&A
      is more optimistic than the Risk Factors; a negative gap indicates the reverse.<br><br>
      <strong style="color:#e6edf3;">Total Uncertainty</strong> — Mean of Risk and MD&A LM uncertainty-word frequencies
      (words such as "may", "could", "estimate"). High values indicate hedged, forward-looking language.<br><br>
      <strong style="color:#e6edf3;">Anomaly Score</strong> — Composite z-score: |z(tone_gap)| + |z(total_uncertainty)|.
      Captures filings that are simultaneously outliers on both dimensions.<br><br>
      <strong style="color:#e6edf3;">SBERT Semantic Similarity</strong> — Mean cosine similarity between the first sentence
      embedding and all subsequent sentence embeddings of the MD&A section using <code>all-MiniLM-L6-v2</code>.
      Low values indicate a fragmented, topically inconsistent narrative — a potential signal of "window dressing".
    </div>""", unsafe_allow_html=True)

# ── Raw data table ────────────────────────────────────────────────────────────
if show_raw:
    st.markdown("---")
    st.markdown('<p class="section-head">Raw Signal Table</p>', unsafe_allow_html=True)
    display_cols = ["ticker", "risk_tier", "anomaly_score", "tone_gap",
                    "total_uncertainty", "semantic_similarity",
                    "risk_unc", "mda_unc", "risk_net", "mda_net"]
    styled = filtered[display_cols].sort_values("anomaly_score", ascending=False).reset_index(drop=True)
    st.dataframe(styled.style.format({
        "anomaly_score": "{:.4f}", "tone_gap": "{:+.5f}",
        "total_uncertainty": "{:.5f}", "semantic_similarity": "{:.4f}",
        "risk_unc": "{:.5f}", "mda_unc": "{:.5f}",
        "risk_net": "{:+.5f}", "mda_net": "{:+.5f}",
    }).background_gradient(subset=["anomaly_score"], cmap="Reds"),
    use_container_width=True, height=400)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; font-size:0.72rem; color:#484f58; padding-top:1rem; border-top:1px solid #21262d;">
  SEC Disclosure Risk Monitor · Research Build · MDPI FinTech Submission
  &nbsp;·&nbsp; Loughran-McDonald Lexicons + SBERT Semantic Similarity
  &nbsp;·&nbsp; Data: SEC EDGAR 10-K/Q filings, Oct–Dec 2025
</div>
""", unsafe_allow_html=True)