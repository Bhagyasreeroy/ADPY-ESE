import streamlit as st
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.patches import FancyBboxPatch
import numpy as np
import cv2
from wordcloud import WordCloud
from collections import Counter
import io
import requests
import json
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# PAGE CONFIG
st.set_page_config(
    page_title="GATEWAYS 2025",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CUSTOM CSS
st.markdown("""
<style>
    .stApp {
        background:
            radial-gradient(circle at 10% 10%, #efe9ff 0%, transparent 30%),
            radial-gradient(circle at 90% 90%, #dcfce7 0%, transparent 32%),
            #f8f7ff;
        color: #2e1065;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f5f3ff 0%, #ecfeff 100%);
        border-right: 1px solid #d9d6fe;
    }
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #ffffff, #f8faff);
        border: 1px solid #ddd6fe;
        border-radius: 10px;
        padding: 14px;
        box-shadow: 0 8px 20px rgba(124, 58, 237, 0.08);
    }
    div[data-testid="metric-container"] label { color: #6d28d9 !important; font-size:0.78rem !important; }
    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #7c3aed !important; font-size: 1.8rem !important; font-weight: 700 !important;
    }
    .sec-head {
        background: linear-gradient(90deg, #ede9fe, transparent);
        border-left: 4px solid #7c3aed;
        padding: 8px 14px; border-radius: 0 8px 8px 0;
        margin: 18px 0 10px; color: #2e1065;
        font-size: 1rem; font-weight: 600;
    }
    .stTabs [data-baseweb="tab-list"] { background:#ede9fe; border-radius:10px; padding:6px; gap:10px; }
    .stTabs [data-baseweb="tab"] { color:#6b21a8; border-radius:8px; font-weight:600; padding:8px 14px; }
    .stTabs [aria-selected="true"] { background:#ffffff !important; color:#7c3aed !important; }
    #MainMenu, footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

# LOAD DATA

@st.cache_data
def load_data():
    data_path = Path(__file__).resolve().parent / "fest_dataset.csv"
    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()
    return df

df = load_data()

# LOAD INDIA SHAPEFILE
@st.cache_resource
def load_india_states():
    """
    Loads India state boundaries from local shapefile if present.
    Falls back to remote GeoJSON if unavailable.
    """
    local_shp = Path(__file__).resolve().parent / "shapefile" / "india_st.shp"
    url = (
        "https://raw.githubusercontent.com/datameet/maps/master/"
        "Districts/india_states.geojson"
    )
    try:
        gdf = gpd.read_file(local_shp if local_shp.exists() else url)
        for col in gdf.columns:
            if "name" in col.lower() or "state" in col.lower() or "st_nm" in col.lower():
                gdf = gdf.rename(columns={col: "STATE"})
                break
        gdf["STATE"] = gdf["STATE"].str.strip().str.title()
        return gdf
    except Exception:
        return None

india_gdf = load_india_states()

STATE_MAP = {
    "Tamil Nadu":       "Tamil Nadu",
    "Kerala":           "Kerala",
    "Karnataka":        "Karnataka",
    "Telangana":        "Telangana",
    "Andhra Pradesh":   "Andhra Pradesh",
    "Maharashtra":      "Maharashtra",
    "Gujarat":          "Gujarat",
    "Rajasthan":        "Rajasthan",
    "Uttar Pradesh":    "Uttar Pradesh",
    "Delhi":            "Delhi",
    "West Bengal":      "West Bengal",
    "Madhya Pradesh":   "Madhya Pradesh",
    "Punjab":           "Punjab",
    "Haryana":          "Haryana",
}

# SIDEBAR — FILTERS
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:20px 0 8px'>
        <div style='font-size:2.2rem'>🎓</div>
        <div style='color:#7c3aed;font-size:1.2rem;font-weight:800'>GATEWAYS 2025</div>
        <div style='color:#6b21a8;font-size:0.75rem'>National Level Fest Dashboard</div>
    </div>
    <hr style='border-color:#ddd6fe;margin:8px 0 16px'>
    """, unsafe_allow_html=True)

    st.markdown("### 🔍 Filters")
    sel_event   = st.selectbox("Event",      ["All"] + sorted(df["Event Name"].unique()))
    sel_state   = st.selectbox("State",      ["All"] + sorted(df["State"].unique()))
    sel_college = st.selectbox("College",    ["All"] + sorted(df["College"].unique()))
    sel_type    = st.selectbox("Event Type", ["All"] + sorted(df["Event Type"].unique()))
    rating_rng  = st.slider("Rating Range", 1, 5, (1, 5))

    st.markdown(f"""
    <hr style='border-color:#ddd6fe'>
    <div style='color:#6b21a8;font-size:0.72rem;text-align:center'>
        Dataset: {len(df)} records
    </div>""", unsafe_allow_html=True)

# APPLY FILTERS
fdf = df.copy()
if sel_event   != "All": fdf = fdf[fdf["Event Name"]  == sel_event]
if sel_state   != "All": fdf = fdf[fdf["State"]        == sel_state]
if sel_college != "All": fdf = fdf[fdf["College"]      == sel_college]
if sel_type    != "All": fdf = fdf[fdf["Event Type"]   == sel_type]
fdf = fdf[fdf["Rating"].between(*rating_rng)]

if fdf.empty:
    st.warning("No records match the selected filters. Please widen the rating range or reset filters.")
    st.stop()

# HEADER
st.markdown("""
<div style='text-align:center;padding:18px 0 24px'>
    <span style='font-size:1.9rem;font-weight:800;
        background:linear-gradient(90deg,#7c3aed,#06b6d4,#10b981);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent'>
        GATEWAYS 2025
    </span><br>
    <span style='color:#6b21a8;font-size:0.85rem'>
        National Level Fest · Participation &amp; Feedback Intelligence
    </span>
</div>
""", unsafe_allow_html=True)

# KPI CARDS
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Participants",  len(fdf))
k2.metric("Colleges",      fdf["College"].nunique())
k3.metric("States",        fdf["State"].nunique())
k4.metric("Events",        fdf["Event Name"].nunique())
k5.metric("Avg Rating",    f"{fdf['Rating'].mean():.2f}" if len(fdf) else "—")
k6.metric("Total Revenue", f"₹{fdf['Amount Paid'].sum():,}" if len(fdf) else "—")

st.markdown("<br>", unsafe_allow_html=True)

BG   = "#f8f7ff"
CARD = "#ffffff"
ACC  = "#7c3aed"
GRN  = "#10b981"
ORG  = "#f59e0b"
RED  = "#ef4444"
PRP  = "#d946ef"
GRD  = "#ddd6fe"
TXT  = "#2e1065"
DIM  = "#6b21a8"

COLORS = [ACC, GRN, ORG, RED, PRP, "#06b6d4", "#ec4899", "#8b5cf6"]

def dark_fig(figsize=(10, 5)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=BG)
    ax.set_facecolor(CARD)
    ax.tick_params(colors=DIM, labelsize=8)
    ax.xaxis.label.set_color(DIM)
    ax.yaxis.label.set_color(DIM)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRD)
    ax.grid(color=GRD, linewidth=0.5, alpha=0.6)
    return fig, ax

def dark_figs(nrows=1, ncols=2, figsize=(14, 5)):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=BG)
    for ax in (axes.flat if hasattr(axes, "flat") else [axes]):
        ax.set_facecolor(CARD)
        ax.tick_params(colors=DIM, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRD)
        ax.grid(color=GRD, linewidth=0.5, alpha=0.6)
    return fig, axes

def save_fig(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=BG)
    buf.seek(0)
    plt.close(fig)
    return buf

tab1, tab2, tab3 = st.tabs([
    "Participation Trends",
    "Feedback & Ratings",
    "Insights Dashboard"
])

# TAB 1
with tab1:

    st.markdown('<div class="sec-head">State-wise Participation : India Map</div>',
                unsafe_allow_html=True)

    state_counts = fdf.groupby("State").size().reset_index(name="Participants")
    state_counts["State_norm"] = state_counts["State"].map(
        lambda x: STATE_MAP.get(x, x)
    )

    if india_gdf is not None:
        merged = india_gdf.copy()
        merged = merged.merge(
            state_counts.rename(columns={"State_norm": "STATE"}),
            on="STATE", how="left"
        )
        merged["Participants"] = merged["Participants"].fillna(0)

        fig_map, ax_map = plt.subplots(1, 1, figsize=(12, 10), facecolor=BG)
        ax_map.set_facecolor(BG)

        india_gdf.plot(ax=ax_map, color="#e2e8f0", edgecolor=GRD, linewidth=0.5)

        vmax = merged["Participants"].max() or 1
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "gw", ["#ede9fe", "#c4b5fd", "#a78bfa", "#7c3aed", "#4c1d95"]
        )
        merged.plot(
            column="Participants", ax=ax_map,
            cmap=cmap, vmin=0, vmax=vmax,
            edgecolor=GRD, linewidth=0.5,
            missing_kwds={"color": "#e2e8f0"}
        )

        buf_tmp = io.BytesIO()
        ax_map.set_axis_off()
        ax_map.set_title("Participant Distribution Across India",
                         color=TXT, fontsize=14, fontweight="bold", pad=12)
        fig_map.tight_layout(pad=0.5)

        sm = plt.cm.ScalarMappable(cmap=cmap,
                                   norm=mcolors.Normalize(vmin=0, vmax=vmax))
        sm.set_array([])
        cbar = fig_map.colorbar(sm, ax=ax_map, fraction=0.025, pad=0.02)
        cbar.ax.tick_params(colors=DIM, labelsize=7)
        cbar.set_label("Participants", color=DIM, fontsize=8)

        fig_map.savefig(buf_tmp, dpi=130, bbox_inches="tight", facecolor=BG)
        plt.close(fig_map)
        buf_tmp.seek(0)

        img_array = np.frombuffer(buf_tmp.read(), dtype=np.uint8)
        img_cv = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        top_states = merged[merged["Participants"] > 0].nlargest(5, "Participants")

        fig_lbl, ax_lbl = plt.subplots(figsize=(12, 10), facecolor=BG)
        india_gdf.plot(ax=ax_lbl, color="#e2e8f0", edgecolor=GRD, linewidth=0.5)
        ax_lbl.set_axis_off()
        fig_lbl.tight_layout(pad=0.5)
        buf_lbl = io.BytesIO()
        fig_lbl.savefig(buf_lbl, dpi=130, bbox_inches="tight", facecolor=BG)
        plt.close(fig_lbl)

        h, w = img_cv.shape[:2]
        overlay = img_cv.copy()
        cv2.rectangle(overlay, (10, 10), (220, 35 + 22 * len(top_states)),
                      (255, 255, 255), -1)
        cv2.addWeighted(overlay, 0.75, img_cv, 0.25, 0, img_cv)
        cv2.putText(img_cv, "Top Participating States",
                    (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (237, 58, 124), 1, cv2.LINE_AA)
        for i, (_, row) in enumerate(top_states.iterrows()):
            label = f"{row['STATE']}: {int(row['Participants'])}"
            cv2.putText(img_cv, label,
                        (18, 52 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (15, 23, 42), 1, cv2.LINE_AA)

        _, buf_cv = cv2.imencode(".png", img_cv)
        st.image(buf_cv.tobytes(), use_container_width=True)

    else:
        st.warning("GeoJSON unavailable — showing bar chart fallback.")
        fig_fb, ax_fb = dark_fig(figsize=(10, 5))
        sc = state_counts.sort_values("Participants", ascending=True)
        bars = ax_fb.barh(sc["State"], sc["Participants"],
                          color=ACC, edgecolor="none")
        ax_fb.set_title("Participants by State", color=TXT, fontweight="bold")
        ax_fb.set_xlabel("Participants", color=DIM)
        for bar in bars:
            ax_fb.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                       f"{int(bar.get_width())}", va="center",
                       color=TXT, fontsize=7)
        st.image(save_fig(fig_fb), use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="sec-head">Event-wise Participation</div>',
                    unsafe_allow_html=True)
        ev = fdf["Event Name"].value_counts()
        fig_ev, ax_ev = dark_fig(figsize=(7, 4))
        wedges, texts, autotexts = ax_ev.pie(
            ev.values, labels=ev.index,
            autopct="%1.1f%%", startangle=140,
            colors=COLORS[:len(ev)],
            pctdistance=0.82,
            wedgeprops=dict(linewidth=1.5, edgecolor=BG)
        )
        for t in texts:   t.set_color(DIM); t.set_fontsize(8)
        for a in autotexts: a.set_color(BG); a.set_fontsize(7); a.set_fontweight("bold")
        ax_ev.set_facecolor(BG)
        ax_ev.set_title("Event Distribution", color=TXT, fontweight="bold", fontsize=10)
        st.image(save_fig(fig_ev), use_container_width=True)

    with col_b:
        st.markdown('<div class="sec-head">Top Colleges by Participation</div>',
                    unsafe_allow_html=True)
        top_col = fdf["College"].value_counts().head(10)
        fig_cl, ax_cl = dark_fig(figsize=(7, 4))
        bars = ax_cl.barh(top_col.index[::-1], top_col.values[::-1],
                          color=COLORS * 2, edgecolor="none")
        ax_cl.set_title("College-wise Count", color=TXT, fontweight="bold", fontsize=10)
        ax_cl.set_xlabel("Count", color=DIM)
        for bar in bars:
            ax_cl.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                       str(int(bar.get_width())), va="center",
                       color=TXT, fontsize=7)
        st.image(save_fig(fig_cl), use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown('<div class="sec-head">Individual vs Group Events</div>',
                    unsafe_allow_html=True)
        et = fdf["Event Type"].value_counts()
        fig_et, ax_et = dark_fig(figsize=(6, 3.5))
        ax_et.bar(et.index, et.values, color=[ACC, GRN], edgecolor=BG, width=0.4)
        for i, (idx, val) in enumerate(et.items()):
            ax_et.text(i, val + 0.5, str(val), ha="center",
                       color=TXT, fontsize=9, fontweight="bold")
        ax_et.set_title("Event Type Breakdown", color=TXT, fontweight="bold", fontsize=10)
        ax_et.set_ylabel("Count", color=DIM)
        ax_et.set_facecolor(CARD)
        st.image(save_fig(fig_et), use_container_width=True)

    with col_d:
        st.markdown('<div class="sec-head">Revenue by Event</div>',
                    unsafe_allow_html=True)
        rev = fdf.groupby("Event Name")["Amount Paid"].sum().sort_values()
        fig_rv, ax_rv = dark_fig(figsize=(6, 3.5))
        bars = ax_rv.barh(rev.index, rev.values,
                          color=ORG, edgecolor="none")
        for bar in bars:
            ax_rv.text(bar.get_width() + 100,
                       bar.get_y() + bar.get_height() / 2,
                       f"₹{int(bar.get_width()):,}", va="center",
                       color=TXT, fontsize=7)
        ax_rv.set_title("Revenue Generated per Event", color=TXT,
                        fontweight="bold", fontsize=10)
        ax_rv.set_xlabel("Amount (₹)", color=DIM)
        st.image(save_fig(fig_rv), use_container_width=True)

# TAB 2
with tab2:

    st.markdown('<div class="sec-head">Rating Distribution</div>',
                unsafe_allow_html=True)
    r1, r2 = st.columns(2)

    with r1:
        rat = fdf["Rating"].value_counts().sort_index()
        fig_rd, ax_rd = dark_fig(figsize=(6, 3.8))
        bar_colors = [RED, ORG, "#ffa657", GRN, ACC]
        bars = ax_rd.bar(rat.index.astype(str), rat.values,
                         color=bar_colors[:len(rat)], edgecolor=BG, width=0.55)
        for bar in bars:
            ax_rd.text(bar.get_x() + bar.get_width() / 2,
                       bar.get_height() + 0.3,
                       str(int(bar.get_height())),
                       ha="center", color=TXT, fontsize=9, fontweight="bold")
        ax_rd.set_xlabel("Rating (1–5)", color=DIM)
        ax_rd.set_ylabel("Count", color=DIM)
        ax_rd.set_title("Overall Rating Distribution", color=TXT,
                        fontweight="bold", fontsize=10)
        st.image(save_fig(fig_rd), use_container_width=True)

    with r2:
        avg_ev = fdf.groupby("Event Name")["Rating"].mean().sort_values()
        fig_ae, ax_ae = dark_fig(figsize=(6, 3.8))
        bars = ax_ae.barh(avg_ev.index, avg_ev.values,
                          color=PRP, edgecolor="none")
        ax_ae.set_xlim(0, 5.5)
        for bar in bars:
            ax_ae.text(bar.get_width() + 0.05,
                       bar.get_y() + bar.get_height() / 2,
                       f"{bar.get_width():.2f}", va="center",
                       color=TXT, fontsize=8)
        ax_ae.set_title("Avg Rating per Event", color=TXT,
                        fontweight="bold", fontsize=10)
        ax_ae.set_xlabel("Avg Rating", color=DIM)
        st.image(save_fig(fig_ae), use_container_width=True)

    st.markdown('<div class="sec-head">Feedback Word Cloud</div>',
                unsafe_allow_html=True)

    wc1, wc2 = st.columns(2)

    def make_wordcloud_cv(text_series, title, bg="#f8fafc", colormap="cool"):
        """Generate WordCloud then enhance with OpenCV post-processing."""
        all_text = " ".join(text_series.dropna().tolist())
        wc = WordCloud(
            width=700, height=380,
            background_color=bg,
            colormap=colormap,
            max_words=80,
            min_font_size=9,
            collocations=False
        ).generate(all_text)

        wc_img = wc.to_array()            
        wc_bgr = cv2.cvtColor(wc_img, cv2.COLOR_RGB2BGR)

        rows, cols = wc_bgr.shape[:2]
        kernel_x = cv2.getGaussianKernel(cols, cols * 0.6)
        kernel_y = cv2.getGaussianKernel(rows, rows * 0.6)
        kernel   = kernel_y * kernel_x.T
        mask     = kernel / kernel.max()
        vignette = (wc_bgr * mask[:, :, np.newaxis]).astype(np.uint8)

        sharp_k  = np.array([[0, -0.3, 0], [-0.3, 2.2, -0.3], [0, -0.3, 0]])
        sharpened = cv2.filter2D(vignette, -1, sharp_k)

        title_bar = np.full((40, cols, 3), (255, 255, 255), dtype=np.uint8)
        cv2.putText(title_bar, title, (10, 27),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55,
                    (237, 58, 124), 1, cv2.LINE_AA)
        final = np.vstack([title_bar, sharpened])

        _, buf = cv2.imencode(".png", final)
        return buf.tobytes()

    with wc1:
        wc_all = make_wordcloud_cv(
            fdf["Feedback on Fest"], "All Feedback", colormap="Blues"
        )
        st.image(wc_all, use_container_width=True)

    with wc2:
        best = fdf[fdf["Rating"] >= 4]["Feedback on Fest"]
        wc_pos = make_wordcloud_cv(best, "High Rating Feedback", colormap="Greens")
        st.image(wc_pos, use_container_width=True)

    st.markdown('<div class="sec-head">Top Feedback Keywords</div>',
                unsafe_allow_html=True)

    stopwords = {"and", "the", "a", "an", "is", "in", "it", "of", "to",
                 "was", "for", "with", "on", "are", "very", "good", "but"}
    all_words = " ".join(fdf["Feedback on Fest"].dropna()).lower().split()
    filtered  = [w.strip(".,!?") for w in all_words if w not in stopwords and len(w) > 3]
    top_kw    = Counter(filtered).most_common(15)
    kw_df     = pd.DataFrame(top_kw, columns=["Word", "Count"])

    fig_kw, ax_kw = dark_fig(figsize=(12, 3.8))
    bar_c = ax_kw.bar(kw_df["Word"], kw_df["Count"],
                      color=[COLORS[i % len(COLORS)] for i in range(len(kw_df))],
                      edgecolor=BG)
    for bar in bar_c:
        ax_kw.text(bar.get_x() + bar.get_width() / 2,
                   bar.get_height() + 0.2,
                   str(int(bar.get_height())),
                   ha="center", color=TXT, fontsize=8, fontweight="bold")
    ax_kw.set_ylabel("Frequency", color=DIM)
    ax_kw.set_title("Top Feedback Keywords", color=TXT, fontweight="bold", fontsize=10)
    plt.xticks(rotation=35, ha="right")
    st.image(save_fig(fig_kw), use_container_width=True)

    st.markdown('<div class="sec-head">Rating by College : Heat Table</div>',
                unsafe_allow_html=True)

    pivot = fdf.groupby(["College", "Rating"]).size().unstack(fill_value=0)
    fig_ht, ax_ht = plt.subplots(figsize=(12, max(4, len(pivot) * 0.45)),
                                  facecolor=BG)
    ax_ht.set_facecolor(BG)
    cmap_ht = mcolors.LinearSegmentedColormap.from_list(
        "ht", ["#f5f3ff", "#c4b5fd", "#7c3aed"]
    )
    im = ax_ht.imshow(pivot.values, cmap=cmap_ht, aspect="auto")
    ax_ht.set_xticks(range(len(pivot.columns)))
    ax_ht.set_yticks(range(len(pivot.index)))
    ax_ht.set_xticklabels([f"⭐{c}" for c in pivot.columns],
                           color=DIM, fontsize=8)
    ax_ht.set_yticklabels(pivot.index, color=DIM, fontsize=7)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if val > 0:
                ax_ht.text(j, i, str(val), ha="center", va="center",
                           color=TXT, fontsize=7, fontweight="bold")
    ax_ht.set_title("Rating Distribution per College", color=TXT,
                    fontweight="bold", fontsize=10)
    plt.colorbar(im, ax=ax_ht, fraction=0.02, pad=0.02).ax.tick_params(
        colors=DIM, labelsize=7)
    fig_ht.tight_layout()
    st.image(save_fig(fig_ht), use_container_width=True)

# TAB 3 
with tab3:

    st.markdown('<div class="sec-head">Summary Insights : At a Glance</div>',
                unsafe_allow_html=True)

    fig_g, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor=BG)
    fig_g.suptitle("GATEWAYS 2025 : Core Analytics Overview",
                   color=TXT, fontsize=13, fontweight="bold", y=0.98)

    ax1 = axes[0, 0]
    ax1.set_facecolor(CARD)
    sc8 = state_counts.nlargest(8, "Participants")
    bars1 = ax1.bar(sc8["State"], sc8["Participants"],
                    color=ACC, edgecolor=BG)
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.2,
                 str(int(bar.get_height())),
                 ha="center", color=TXT, fontsize=7, fontweight="bold")
    ax1.set_title("Top States by Participation", color=TXT,
                  fontweight="bold", fontsize=9)
    ax1.tick_params(colors=DIM, labelsize=7)
    ax1.set_ylabel("Participants", color=DIM, fontsize=8)
    plt.setp(ax1.get_xticklabels(), rotation=30, ha="right")
    for sp in ax1.spines.values(): sp.set_edgecolor(GRD)
    ax1.grid(color=GRD, linewidth=0.4, alpha=0.5, axis="y")

    ax2 = axes[0, 1]
    ax2.set_facecolor(CARD)
    events_list = sorted(fdf["Event Name"].unique())
    bp_data     = [fdf[fdf["Event Name"] == e]["Rating"].values for e in events_list]
    bp = ax2.boxplot(bp_data, patch_artist=True, notch=False,
                     medianprops=dict(color=BG, linewidth=2))
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(COLORS[i % len(COLORS)])
        patch.set_alpha(0.85)
    for element in ["whiskers", "caps", "fliers"]:
        plt.setp(bp[element], color=DIM)
    ax2.set_xticks(range(1, len(events_list) + 1))
    ax2.set_xticklabels(events_list, rotation=30, ha="right",
                        color=DIM, fontsize=7)
    ax2.set_title("Rating Distribution per Event",
                  color=TXT, fontweight="bold", fontsize=9)
    ax2.tick_params(colors=DIM, labelsize=7)
    ax2.set_ylabel("Rating", color=DIM, fontsize=8)
    for sp in ax2.spines.values(): sp.set_edgecolor(GRD)
    ax2.grid(color=GRD, linewidth=0.4, alpha=0.5, axis="y")

    ax3 = axes[1, 0]
    ax3.set_facecolor(CARD)
    rev_type = fdf.groupby(["Event Name", "Event Type"])["Amount Paid"].sum().unstack(fill_value=0)
    bottom = np.zeros(len(rev_type))
    for i, col in enumerate(rev_type.columns):
        bars3 = ax3.bar(rev_type.index, rev_type[col],
                        bottom=bottom,
                        color=[ACC, GRN][i % 2],
                        edgecolor=BG, label=col)
        bottom += rev_type[col].values
    ax3.set_title("Revenue by Event & Type", color=TXT,
                  fontweight="bold", fontsize=9)
    ax3.tick_params(colors=DIM, labelsize=7)
    ax3.set_ylabel("Revenue (₹)", color=DIM, fontsize=8)
    ax3.legend(fontsize=7, facecolor=CARD, labelcolor=TXT,
               edgecolor=GRD, framealpha=0.8)
    plt.setp(ax3.get_xticklabels(), rotation=30, ha="right")
    for sp in ax3.spines.values(): sp.set_edgecolor(GRD)
    ax3.grid(color=GRD, linewidth=0.4, alpha=0.5, axis="y")

    ax4 = axes[1, 1]
    ax4.set_facecolor(CARD)
    avg_st = fdf.groupby("State")["Rating"].mean().sort_values(ascending=False).head(8)
    bars4  = ax4.bar(avg_st.index, avg_st.values,
                     color=ORG, edgecolor=BG)
    for bar in bars4:
        ax4.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.02,
                 f"{bar.get_height():.2f}",
                 ha="center", color=TXT, fontsize=7, fontweight="bold")
    ax4.set_ylim(0, 5.5)
    ax4.set_title("Avg Rating : Top 8 States", color=TXT,
                  fontweight="bold", fontsize=9)
    ax4.tick_params(colors=DIM, labelsize=7)
    ax4.set_ylabel("Avg Rating", color=DIM, fontsize=8)
    plt.setp(ax4.get_xticklabels(), rotation=30, ha="right")
    for sp in ax4.spines.values(): sp.set_edgecolor(GRD)
    ax4.grid(color=GRD, linewidth=0.4, alpha=0.5, axis="y")

    fig_g.tight_layout(rect=[0, 0, 1, 0.97])
    st.image(save_fig(fig_g), use_container_width=True)

    st.markdown('<div class="sec-head">Automated Key Insights</div>',
                unsafe_allow_html=True)

    top_state  = state_counts.loc[state_counts["Participants"].idxmax()]
    top_event  = fdf["Event Name"].value_counts().idxmax()
    top_colleg = fdf["College"].value_counts().idxmax()
    best_rated = fdf.groupby("Event Name")["Rating"].mean().idxmax()
    total_rev  = fdf["Amount Paid"].sum()
    pct_grp    = (fdf["Event Type"] == "Group").mean() * 100
    pct_ind    = 100 - pct_grp
    lowest_rat = fdf.groupby("Event Name")["Rating"].mean().idxmin()

    insights = [
        ("Top State",        f"{top_state['State']} leads with **{int(top_state['Participants'])}** participants."),
        ("Most Popular Event",f"**{top_event}** attracted the highest number of participants."),
        ("Top College",       f"**{top_colleg}** sent the most participants to the fest."),
        ("Best-Rated Event",  f"**{best_rated}** received the highest average rating."),
        ("Needs Improvement", f"**{lowest_rat}** has the lowest average rating, review logistics."),
        ("Total Revenue",     f"Fest collected **₹{total_rev:,}** across all events."),
        ("Event Mix",         f"**{pct_grp:.1f}%** group vs **{pct_ind:.1f}%** individual participation."),
    ]

    cols_ins = st.columns(3)
    for i, (title, text) in enumerate(insights):
        with cols_ins[i % 3]:
            st.markdown(f"""
            <div style='background:#ffffff;border:1px solid #ddd6fe;
                border-radius:10px;padding:14px 16px;margin-bottom:12px;
                border-left:3px solid #7c3aed'>
                <div style='color:#6b21a8;font-size:0.72rem;margin-bottom:4px'>{title}</div>
                <div style='color:#2e1065;font-size:0.88rem'>{text.replace("**","<b>").replace("**","</b>")}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec-head">Raw Data Explorer</div>',
                unsafe_allow_html=True)
    st.dataframe(
        fdf.reset_index(drop=True),
        use_container_width=True,
        height=320
    )
    st.download_button(
        "Download Filtered Data as CSV",
        data=fdf.to_csv(index=False),
        file_name="gateways2025_filtered.csv",
        mime="text/csv"
    )
