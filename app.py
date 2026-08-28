"""
app.py  —  Traffic Sign Recognition Robustness Testing
========================================================
Live, interactive Streamlit dashboard for the mini-project review.

Run with:
    streamlit run app.py
"""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from src.dataset_generator import make_dataset, CLASS_NAMES, NUM_CLASSES
from src.degradation import (
    BLUR_LEVELS, LOWLIGHT_LEVELS,
    apply_blur, apply_low_light, degrade_batch,
)
from src.feature_extraction import extract_features
from src.train_models import train_all
from src.evaluate import build_robustness_table, robustness_ranking

# ─────────────────────────────── PAGE CONFIG ──────────────────────────────────
st.set_page_config(
    page_title="Traffic Sign Recognition — Robustness Testing",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────── CUSTOM CSS ───────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Dark gradient header */
  .main-header {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    padding: 2.5rem 2rem 2rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    color: white;
    text-align: center;
    box-shadow: 0 8px 32px rgba(48,43,99,0.45);
  }
  .main-header h1 { font-size: 2.3rem; font-weight: 800; margin: 0 0 .4rem 0; letter-spacing: -1px; }
  .main-header p  { font-size: 1.05rem; opacity: .85; margin: 0; }

  /* Metric cards */
  .metric-card {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    color: white;
    box-shadow: 0 4px 16px rgba(0,0,0,.35);
  }
  .metric-card .label { font-size: .78rem; opacity: .7; text-transform: uppercase; letter-spacing: .08em; }
  .metric-card .value { font-size: 2rem; font-weight: 700; color: #a78bfa; }
  .metric-card .sub   { font-size: .82rem; opacity: .65; }

  /* Tab strip */
  .stTabs [data-baseweb="tab-list"] {
    background: #1a1a2e;
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: rgba(255,255,255,.6);
    font-weight: 600;
    font-size: .88rem;
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    color: white !important;
  }

  /* Section headers */
  .section-title {
    font-size: 1.15rem; font-weight: 700;
    border-left: 4px solid #667eea;
    padding-left: .75rem;
    margin: 1.2rem 0 .8rem 0;
    color: #e2e8f0;
  }

  /* Status badge */
  .badge-green { background:#065f46; color:#6ee7b7; padding:2px 10px; border-radius:99px; font-size:.8rem; font-weight:600; }
  .badge-red   { background:#7f1d1d; color:#fca5a5; padding:2px 10px; border-radius:99px; font-size:.8rem; font-weight:600; }

  /* Sidebar */
  section[data-testid="stSidebar"] { background: #0f0c29 !important; }
  section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────── HEADER ───────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>🚦 Traffic Sign Recognition</h1>
  <p>Robustness Testing of ML Algorithms Under Blur &amp; Low-Light Conditions</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────── SIDEBAR ──────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Project Settings")
    n_train = st.slider("Train images / class", 50, 200, 100, 10)
    n_test  = st.slider("Test images / class",  20, 60,  30,  5)
    seed    = st.number_input("Random seed", value=42, step=1)
    st.divider()
    st.markdown("### 📚 ML Algorithms")
    st.markdown("""
    - Logistic Regression  
    - SVM (RBF Kernel)  
    - Random Forest  
    - KNN (k=5)  
    - Decision Tree  
    """)
    st.divider()
    st.markdown("### 🎓 Features Used")
    st.markdown("**HOG** (shape/edges)  \n**Colour Histogram** (red/blue/yellow signs)")
    st.divider()
    st.caption("Mini Project — Traffic Sign Recognition Robustness | 2026")

# ─────────────────────────────── SESSION STATE ────────────────────────────────
for key in ["dataset_ready", "trained_ready", "robustness_ready"]:
    if key not in st.session_state:
        st.session_state[key] = False

# ─────────────────────────────── TABS ────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Dataset Viewer",
    "🤖 Train & Compare",
    "🌫️ Blur Robustness",
    "🌑 Low-Light Robustness",
    "🔥 Heatmap & Ranking",
    "📋 Confusion Matrix",
    "🖼️ Sample Predictions",
])

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — DATASET VIEWER
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">Synthetic Traffic Sign Dataset</div>', unsafe_allow_html=True)

    col_info1, col_info2, col_info3, col_info4 = st.columns(4)
    with col_info1:
        st.markdown(f'<div class="metric-card"><div class="label">Classes</div><div class="value">{NUM_CLASSES}</div><div class="sub">Sign types</div></div>', unsafe_allow_html=True)
    with col_info2:
        st.markdown(f'<div class="metric-card"><div class="label">Train/class</div><div class="value">{n_train}</div><div class="sub">Images</div></div>', unsafe_allow_html=True)
    with col_info3:
        st.markdown(f'<div class="metric-card"><div class="label">Test/class</div><div class="value">{n_test}</div><div class="sub">Images</div></div>', unsafe_allow_html=True)
    with col_info4:
        st.markdown(f'<div class="metric-card"><div class="label">Image Size</div><div class="value">64²</div><div class="sub">pixels RGB</div></div>', unsafe_allow_html=True)

    st.markdown("")

    if st.button("🔄 Generate Dataset", type="primary", key="btn_gen_dataset"):
        with st.spinner("Generating synthetic traffic signs..."):
            (X_train, y_train), (X_test, y_test) = make_dataset(n_train, n_test, int(seed))
            st.session_state["X_train"] = X_train
            st.session_state["y_train"] = y_train
            st.session_state["X_test"]  = X_test
            st.session_state["y_test"]  = y_test
            st.session_state["dataset_ready"] = True
            st.session_state["trained_ready"]  = False
            st.session_state["robustness_ready"] = False
        st.success(f"✅ Dataset ready!  Train: {X_train.shape}   Test: {X_test.shape}")

    if st.session_state["dataset_ready"]:
        X_train = st.session_state["X_train"]
        y_train = st.session_state["y_train"]
        X_test  = st.session_state["X_test"]
        y_test  = st.session_state["y_test"]

        # Class gallery
        st.markdown('<div class="section-title">One Sample Per Class</div>', unsafe_allow_html=True)
        cols = st.columns(NUM_CLASSES)
        for c in range(NUM_CLASSES):
            idx = np.where(y_train == c)[0][0]
            cols[c].image(X_train[idx], caption=CLASS_NAMES[c], use_container_width=True)

        # Class distribution chart
        st.markdown('<div class="section-title">Class Distribution</div>', unsafe_allow_html=True)
        dist_df = pd.DataFrame({
            "Class": CLASS_NAMES,
            "Train": [int(np.sum(y_train == c)) for c in range(NUM_CLASSES)],
            "Test":  [int(np.sum(y_test  == c)) for c in range(NUM_CLASSES)],
        }).set_index("Class")
        st.bar_chart(dist_df, color=["#667eea", "#f093fb"])

        # Live degradation preview
        st.markdown('<div class="section-title">Live Degradation Preview</div>', unsafe_allow_html=True)
        col_sel1, col_sel2 = st.columns(2)
        sign_choice = col_sel1.selectbox("Pick a sign class", CLASS_NAMES, key="deg_class")
        deg_type    = col_sel2.radio("Degradation type", ["Blur", "Low-Light"], horizontal=True, key="deg_type")

        c_idx = CLASS_NAMES.index(sign_choice)
        sample_img = X_test[np.where(y_test == c_idx)[0][0]]

        if deg_type == "Blur":
            levels = list(BLUR_LEVELS.items())
            slider_labels = ["Clean"] + [n for n, _ in levels]
            choice = st.select_slider("Blur level", options=slider_labels, key="blur_slider")
            if choice == "Clean":
                show_img = sample_img
            else:
                show_img = apply_blur(sample_img, dict(levels)[choice])
        else:
            levels = list(LOWLIGHT_LEVELS.items())
            slider_labels = ["Clean"] + [n for n, _ in levels]
            choice = st.select_slider("Low-Light level", options=slider_labels, key="ll_slider")
            if choice == "Clean":
                show_img = sample_img
            else:
                show_img = apply_low_light(sample_img, dict(levels)[choice])

        c1, c2, c3 = st.columns([1, 2, 1])
        c2.image(show_img, caption=f"{sign_choice} — {choice}", width=220)

        # Strip showing all degradation levels side by side
        st.markdown("**All degradation levels at a glance:**")
        all_cols = st.columns(7)
        all_cols[0].image(sample_img, caption="Clean", use_container_width=True)
        for i, (nm, k) in enumerate(BLUR_LEVELS.items(), 1):
            all_cols[i].image(apply_blur(sample_img, k), caption=nm, use_container_width=True)
        for i, (nm, f) in enumerate(LOWLIGHT_LEVELS.items(), 4):
            all_cols[i].image(apply_low_light(sample_img, f), caption=nm, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — TRAIN & COMPARE
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">Model Training & Baseline Comparison</div>', unsafe_allow_html=True)

    if not st.session_state["dataset_ready"]:
        st.warning("⚠️ Please generate the dataset first (Tab 1).")
    else:
        if st.button("🚀 Train All 5 Models", type="primary", key="btn_train"):
            X_train = st.session_state["X_train"]
            y_train = st.session_state["y_train"]
            X_test  = st.session_state["X_test"]
            y_test  = st.session_state["y_test"]

            with st.spinner("Extracting HOG + colour histogram features..."):
                F_train = extract_features(X_train)
                F_test  = extract_features(X_test)
                scaler  = StandardScaler().fit(F_train)
                F_train_s = scaler.transform(F_train)
                F_test_s  = scaler.transform(F_test)
                st.session_state["F_test_s"] = F_test_s
                st.session_state["scaler"]   = scaler
                st.session_state["F_train_s"] = F_train_s
                st.session_state["feat_len"] = F_train.shape[1]

            progress_bar = st.progress(0, text="Training models...")
            models_to_train = ["Logistic Regression", "SVM (RBF Kernel)", "Random Forest", "KNN (k=5)", "Decision Tree"]
            trained = {}
            rows    = []

            from src.train_models import get_models
            from sklearn.metrics import accuracy_score
            all_models = get_models()

            for i, (name, m) in enumerate(all_models.items()):
                progress_bar.progress((i) / 5, text=f"Training {name}...")
                t0 = time.time()
                m.fit(F_train_s, y_train)
                fit_t = time.time() - t0
                pred  = m.predict(F_test_s)
                acc   = accuracy_score(y_test, pred)
                trained[name] = m
                rows.append({"Algorithm": name, "Train Time (s)": round(fit_t, 2), "Accuracy (%)": round(acc * 100, 2)})
                progress_bar.progress((i + 1) / 5, text=f"✅ {name} done — {acc*100:.1f}%")

            progress_bar.progress(1.0, text="All models trained!")
            st.session_state["trained"]  = trained
            st.session_state["rows"]     = rows
            st.session_state["trained_ready"]    = True
            st.session_state["robustness_ready"] = False

        if st.session_state["trained_ready"]:
            rows    = st.session_state["rows"]
            trained = st.session_state["trained"]
            baseline_df = pd.DataFrame(rows)

            # Metric cards
            best_row = baseline_df.loc[baseline_df["Accuracy (%)"].idxmax()]
            worst_row = baseline_df.loc[baseline_df["Accuracy (%)"].idxmin()]
            m1, m2, m3, m4 = st.columns(4)
            m1.markdown(f'<div class="metric-card"><div class="label">Best Accuracy</div><div class="value">{best_row["Accuracy (%)"]:.1f}%</div><div class="sub">{best_row["Algorithm"]}</div></div>', unsafe_allow_html=True)
            m2.markdown(f'<div class="metric-card"><div class="label">Feature Length</div><div class="value">{st.session_state["feat_len"]}</div><div class="sub">HOG + Hist dims</div></div>', unsafe_allow_html=True)
            m3.markdown(f'<div class="metric-card"><div class="label">Models Trained</div><div class="value">5</div><div class="sub">Classical ML</div></div>', unsafe_allow_html=True)
            m4.markdown(f'<div class="metric-card"><div class="label">Lowest Accuracy</div><div class="value">{worst_row["Accuracy (%)"]:.1f}%</div><div class="sub">{worst_row["Algorithm"]}</div></div>', unsafe_allow_html=True)
            st.markdown("")

            # Bar chart
            st.markdown('<div class="section-title">Baseline Accuracy Comparison (Clean Test Images)</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(9, 4))
            fig.patch.set_facecolor("#0f0c29")
            ax.set_facecolor("#1a1a2e")
            order = baseline_df.sort_values("Accuracy (%)", ascending=False)
            colors = ["#a78bfa", "#818cf8", "#6366f1", "#4f46e5", "#4338ca"]
            bars = ax.bar(order["Algorithm"], order["Accuracy (%)"], color=colors, edgecolor="none", width=0.55)
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", color="white", fontsize=10, fontweight="bold")
            ax.set_ylabel("Test Accuracy (%)", color="white")
            ax.set_title("Baseline Accuracy — Clean Test Images", color="white", fontsize=13, fontweight="bold", pad=12)
            ax.set_ylim(0, 115)
            ax.tick_params(colors="white"); ax.spines[:].set_color("#333")
            for label in ax.get_xticklabels():
                label.set_color("white"); label.set_rotation(15); label.set_ha("right")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            # Table
            st.markdown('<div class="section-title">Detailed Results Table</div>', unsafe_allow_html=True)
            display_df = baseline_df.sort_values("Accuracy (%)", ascending=False).reset_index(drop=True)
            display_df.index += 1
            st.dataframe(
                display_df.style
                  .background_gradient(subset=["Accuracy (%)"], cmap="RdYlGn", vmin=0, vmax=100)
                  .format({"Accuracy (%)": "{:.2f}%", "Train Time (s)": "{:.2f}s"}),
                use_container_width=True
            )

# ══════════════════════════════════════════════════════════════════════════════
#  HELPER — run robustness if not already done
# ══════════════════════════════════════════════════════════════════════════════
def _ensure_robustness():
    if st.session_state.get("robustness_ready"):
        return True
    if not st.session_state.get("trained_ready"):
        st.warning("⚠️ Please train models first (Tab 2).")
        return False

    with st.spinner("Evaluating robustness under all degradation conditions..."):
        trained = st.session_state["trained"]
        scaler  = st.session_state["scaler"]
        X_test  = st.session_state["X_test"]
        y_test  = st.session_state["y_test"]
        blur_df,  blur_preds = build_robustness_table(trained, scaler, X_test, y_test, BLUR_LEVELS,     "blur")
        ll_df,    ll_preds   = build_robustness_table(trained, scaler, X_test, y_test, LOWLIGHT_LEVELS, "lowlight")
        st.session_state["blur_df"]    = blur_df
        st.session_state["ll_df"]      = ll_df
        st.session_state["blur_preds"] = blur_preds
        st.session_state["ll_preds"]   = ll_preds
        st.session_state["robustness_ready"] = True
    return True

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — BLUR ROBUSTNESS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">Accuracy vs. Blur Severity — All 5 Algorithms</div>', unsafe_allow_html=True)
    if _ensure_robustness():
        blur_df = st.session_state["blur_df"]
        blur_pct = (blur_df * 100).round(2)

        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor("#0f0c29"); ax.set_facecolor("#1a1a2e")
        palette = ["#a78bfa", "#f472b6", "#34d399", "#fb923c", "#60a5fa"]
        for (name, col), color in zip(blur_pct.items(), palette):
            ax.plot(blur_pct.index, col, marker="o", linewidth=2.5, color=color, label=name)
        ax.set_ylabel("Test Accuracy (%)", color="white")
        ax.set_title("Accuracy vs. Blur Severity", color="white", fontsize=13, fontweight="bold")
        ax.tick_params(colors="white"); ax.spines[:].set_color("#333")
        for lbl in ax.get_xticklabels(): lbl.set_color("white"); lbl.set_rotation(10)
        ax.set_ylim(0, 105); ax.legend(facecolor="#1a1a2e", labelcolor="white", edgecolor="#333")
        ax.grid(True, alpha=0.2, color="white")
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        st.markdown('<div class="section-title">Blur Robustness Table</div>', unsafe_allow_html=True)
        st.dataframe(
            blur_pct.style
              .background_gradient(cmap="RdYlGn", vmin=0, vmax=100)
              .format("{:.1f}%"),
            use_container_width=True
        )

        # Accuracy drop
        st.markdown('<div class="section-title">Accuracy Drop from Clean</div>', unsafe_allow_html=True)
        drop_df = (blur_pct.loc["Clean"] - blur_pct.drop(index="Clean")).round(2)
        st.dataframe(
            drop_df.style
              .background_gradient(cmap="Reds", vmin=0, vmax=30)
              .format("{:.1f} pts"),
            use_container_width=True
        )

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — LOW-LIGHT ROBUSTNESS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-title">Accuracy vs. Low-Light Severity — All 5 Algorithms</div>', unsafe_allow_html=True)
    if _ensure_robustness():
        ll_df  = st.session_state["ll_df"]
        ll_pct = (ll_df * 100).round(2)

        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor("#0f0c29"); ax.set_facecolor("#1a1a2e")
        palette = ["#a78bfa", "#f472b6", "#34d399", "#fb923c", "#60a5fa"]
        for (name, col), color in zip(ll_pct.items(), palette):
            ax.plot(ll_pct.index, col, marker="s", linewidth=2.5, color=color, label=name)
        ax.set_ylabel("Test Accuracy (%)", color="white")
        ax.set_title("Accuracy vs. Low-Light Severity", color="white", fontsize=13, fontweight="bold")
        ax.tick_params(colors="white"); ax.spines[:].set_color("#333")
        for lbl in ax.get_xticklabels(): lbl.set_color("white"); lbl.set_rotation(10)
        ax.set_ylim(0, 105); ax.legend(facecolor="#1a1a2e", labelcolor="white", edgecolor="#333")
        ax.grid(True, alpha=0.2, color="white")
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        st.markdown('<div class="section-title">Low-Light Robustness Table</div>', unsafe_allow_html=True)
        st.dataframe(
            ll_pct.style
              .background_gradient(cmap="RdYlGn", vmin=0, vmax=100)
              .format("{:.1f}%"),
            use_container_width=True
        )

        st.markdown('<div class="section-title">Accuracy Drop from Clean</div>', unsafe_allow_html=True)
        drop_df = (ll_pct.loc["Clean"] - ll_pct.drop(index="Clean")).round(2)
        st.dataframe(
            drop_df.style
              .background_gradient(cmap="Reds", vmin=0, vmax=30)
              .format("{:.1f} pts"),
            use_container_width=True
        )

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 5 — HEATMAP & RANKING
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-title">Algorithm × Condition Heatmap</div>', unsafe_allow_html=True)
    if _ensure_robustness():
        blur_df = st.session_state["blur_df"]
        ll_df   = st.session_state["ll_df"]

        combined = pd.concat([blur_df, ll_df.drop(index="Clean")])
        combined_pct = (combined * 100).round(1)

        fig, ax = plt.subplots(figsize=(11, 6))
        fig.patch.set_facecolor("#0f0c29"); ax.set_facecolor("#1a1a2e")
        sns.heatmap(combined_pct.T, annot=True, fmt=".1f", cmap="RdYlGn",
                    vmin=0, vmax=100, linewidths=.5, linecolor="#1a1a2e",
                    ax=ax, cbar_kws={"label": "Accuracy (%)", "shrink": 0.8})
        ax.set_title("Accuracy (%) — Algorithm vs. Degradation Condition",
                     color="white", fontsize=13, fontweight="bold", pad=14)
        ax.set_xlabel("Condition", color="white")
        ax.set_ylabel("Algorithm", color="white")
        ax.tick_params(colors="white")
        for lbl in ax.get_xticklabels(): lbl.set_color("white"); lbl.set_rotation(25); lbl.set_ha("right")
        for lbl in ax.get_yticklabels(): lbl.set_color("white"); lbl.set_rotation(0)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        st.markdown('<div class="section-title">Overall Robustness Ranking</div>', unsafe_allow_html=True)
        st.caption("Lower average drop = more robust under degradation")
        rank = robustness_ranking(combined_pct)

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        fig2.patch.set_facecolor("#0f0c29"); ax2.set_facecolor("#1a1a2e")
        colors = ["#34d399", "#6ee7b7", "#a78bfa", "#f472b6", "#ef4444"]
        ax2.barh(rank.index, rank.values, color=colors[:len(rank)], edgecolor="none")
        ax2.set_xlabel("Avg Accuracy Drop from Clean (pts) — lower = more robust", color="white")
        ax2.set_title("Robustness Ranking", color="white", fontsize=13, fontweight="bold")
        ax2.tick_params(colors="white"); ax2.spines[:].set_color("#333")
        ax2.gca().invert_yaxis() if hasattr(ax2, 'gca') else ax2.invert_yaxis()
        ax2.invert_yaxis()
        ax2.grid(True, alpha=0.2, axis="x", color="white")
        for i, (v, lbl) in enumerate(zip(rank.values, rank.index)):
            ax2.text(v + 0.2, i, f"{v:.1f} pts", va="center", color="white", fontsize=9, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig2); plt.close()

        # Side by side summary
        st.markdown('<div class="section-title">Summary Stats</div>', unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3)
        r1.markdown(f'<div class="metric-card"><div class="label">Most Robust</div><div class="value" style="font-size:1.2rem">{rank.index[0]}</div><div class="sub">Avg drop {rank.iloc[0]:.1f} pts</div></div>', unsafe_allow_html=True)
        r2.markdown(f'<div class="metric-card"><div class="label">Least Robust</div><div class="value" style="font-size:1.2rem">{rank.index[-1]}</div><div class="sub">Avg drop {rank.iloc[-1]:.1f} pts</div></div>', unsafe_allow_html=True)
        blur_avg = combined_pct.loc[list(BLUR_LEVELS.keys())].mean().mean()
        ll_avg   = combined_pct.loc[list(LOWLIGHT_LEVELS.keys())].mean().mean()
        harder   = "Low-Light" if ll_avg < blur_avg else "Blur"
        r3.markdown(f'<div class="metric-card"><div class="label">Harder Condition</div><div class="value" style="font-size:1.2rem">{harder}</div><div class="sub">Lower avg accuracy</div></div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 6 — CONFUSION MATRIX
# ══════════════════════════════════════════════════════════════════════════════
with tab6:
    st.markdown('<div class="section-title">Confusion Matrix & Classification Report — Best Model</div>', unsafe_allow_html=True)
    if not st.session_state.get("trained_ready"):
        st.warning("⚠️ Please train models first (Tab 2).")
    else:
        rows    = st.session_state["rows"]
        trained = st.session_state["trained"]
        F_test_s = st.session_state["F_test_s"]
        y_test   = st.session_state["y_test"]
        baseline_df = pd.DataFrame(rows)

        best_name  = baseline_df.loc[baseline_df["Accuracy (%)"].idxmax(), "Algorithm"]
        best_model = trained[best_name]
        best_pred  = best_model.predict(F_test_s)

        st.info(f"📌 Best model on clean test data: **{best_name}** ({baseline_df['Accuracy (%)'].max():.2f}%)")

        # Model selector
        sel_model = st.selectbox("Select model to inspect", list(trained.keys()), index=list(trained.keys()).index(best_name), key="cm_model_sel")
        sel_pred  = trained[sel_model].predict(F_test_s)
        sel_acc   = (sel_pred == y_test).mean() * 100

        cm = confusion_matrix(y_test, sel_pred)
        fig, ax = plt.subplots(figsize=(11, 8))
        fig.patch.set_facecolor("#0f0c29"); ax.set_facecolor("#1a1a2e")
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    linewidths=.4, linecolor="#0f0c29", ax=ax, cbar=False)
        ax.set_xlabel("Predicted", color="white", fontsize=11)
        ax.set_ylabel("Actual", color="white", fontsize=11)
        ax.set_title(f"Confusion Matrix — {sel_model}  ({sel_acc:.1f}% accuracy)", color="white", fontsize=13, fontweight="bold")
        ax.tick_params(colors="white")
        for lbl in ax.get_xticklabels(): lbl.set_color("white"); lbl.set_rotation(35); lbl.set_ha("right")
        for lbl in ax.get_yticklabels(): lbl.set_color("white"); lbl.set_rotation(0)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        st.markdown('<div class="section-title">Per-Class Classification Report</div>', unsafe_allow_html=True)
        report = classification_report(y_test, sel_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
        report_df = pd.DataFrame(report).T.round(3)
        report_df = report_df.drop(index=["accuracy"], errors="ignore")
        st.dataframe(
            report_df.style
              .background_gradient(subset=["precision", "recall", "f1-score"], cmap="RdYlGn", vmin=0, vmax=1)
              .format({"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}", "support": "{:.0f}"}),
            use_container_width=True
        )

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 7 — SAMPLE PREDICTIONS
# ══════════════════════════════════════════════════════════════════════════════
with tab7:
    st.markdown('<div class="section-title">Sample Predictions Under Degradation</div>', unsafe_allow_html=True)
    if not st.session_state.get("trained_ready"):
        st.warning("⚠️ Please train models first (Tab 2).")
    else:
        _ensure_robustness()
        trained  = st.session_state["trained"]
        scaler   = st.session_state["scaler"]
        X_test   = st.session_state["X_test"]
        y_test   = st.session_state["y_test"]
        rows     = st.session_state["rows"]
        baseline_df = pd.DataFrame(rows)
        best_name = baseline_df.loc[baseline_df["Accuracy (%)"].idxmax(), "Algorithm"]

        col_p1, col_p2, col_p3 = st.columns(3)
        pred_model = col_p1.selectbox("Model", list(trained.keys()), index=list(trained.keys()).index(best_name), key="pred_model")
        pred_type  = col_p2.radio("Degradation", ["Blur", "Low-Light"], horizontal=True, key="pred_deg")
        pred_level = col_p3.selectbox(
            "Severity",
            list(BLUR_LEVELS.keys()) if pred_type == "Blur" else list(LOWLIGHT_LEVELS.keys()),
            key="pred_level"
        )
        n_show = st.slider("Number of images to show", 6, 24, 12, 6, key="n_show")

        if pred_type == "Blur":
            Xd_show = degrade_batch(X_test[:n_show], "blur", BLUR_LEVELS[pred_level])
        else:
            Xd_show = degrade_batch(X_test[:n_show], "lowlight", LOWLIGHT_LEVELS[pred_level])

        Fd_show = extract_features(Xd_show)
        Fd_show_s = scaler.transform(Fd_show)
        preds_show = trained[pred_model].predict(Fd_show_s)

        correct_count = sum(preds_show[i] == y_test[i] for i in range(n_show))
        st.markdown(f"**{pred_model}** under **{pred_level}** — correct: **{correct_count}/{n_show}** "
                    f"({correct_count/n_show*100:.0f}%)")

        cols_per_row = 6
        for row_start in range(0, n_show, cols_per_row):
            row_end = min(row_start + cols_per_row, n_show)
            row_cols = st.columns(row_end - row_start)
            for j, i in enumerate(range(row_start, row_end)):
                correct = preds_show[i] == y_test[i]
                badge = "✅" if correct else "❌"
                row_cols[j].image(Xd_show[i], use_container_width=True)
                row_cols[j].markdown(
                    f"<div style='text-align:center;font-size:.75rem;'>"
                    f"{badge} <b>T:</b>{CLASS_NAMES[y_test[i]]}<br>"
                    f"<b>P:</b>{CLASS_NAMES[preds_show[i]]}</div>",
                    unsafe_allow_html=True
                )
