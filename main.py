"""
main.py
--------
End-to-end runnable pipeline (no notebook needed):

    python main.py

Generates the dataset, extracts features, trains 5 classical ML algorithms,
evaluates them under blur / low-light degradation, and saves every table
and plot into outputs/.

For a *live, presentable* walkthrough with the same content split into
explained steps, open notebooks/TSR_ML_Algorithms_Robustness.ipynb instead —
this script is the reproducible, one-command version of the same pipeline.
"""
import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # safe for headless / terminal runs
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from src.dataset_generator import make_dataset, CLASS_NAMES, NUM_CLASSES
from src.degradation import BLUR_LEVELS, LOWLIGHT_LEVELS, degrade_batch
from src.feature_extraction import extract_features
from src.train_models import train_all
from src.evaluate import evaluate_all_models, build_robustness_table, robustness_ranking

OUT = "outputs"
PLOTS = os.path.join(OUT, "plots")
TABLES = os.path.join(OUT, "tables")
MODELS = os.path.join(OUT, "models")
for d in (PLOTS, TABLES, MODELS):
    os.makedirs(d, exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams["figure.facecolor"] = "white"


def savefig(name):
    path = os.path.join(PLOTS, name)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print("  saved", path)


def main():
    t_start = time.time()

    # ---------------- 1. Dataset ----------------
    print("\n[1/7] Generating dataset ...")
    (X_train, y_train), (X_test, y_test) = make_dataset()
    print(f"  Train: {X_train.shape}   Test: {X_test.shape}   Classes: {NUM_CLASSES}")

    class_counts = pd.DataFrame({
        "Class": CLASS_NAMES,
        "Train images": [np.sum(y_train == c) for c in range(NUM_CLASSES)],
        "Test images": [np.sum(y_test == c) for c in range(NUM_CLASSES)],
    })
    class_counts.to_csv(os.path.join(TABLES, "class_distribution.csv"), index=False)

    fig, axes = plt.subplots(2, 6, figsize=(16, 5.5))
    for c in range(NUM_CLASSES):
        idx = np.where(y_train == c)[0][0]
        ax = axes[c // 6, c % 6]
        ax.imshow(X_train[idx]); ax.set_title(CLASS_NAMES[c], fontsize=9); ax.axis("off")
    plt.suptitle("Dataset scenario — one sample per class", y=1.02, fontsize=13)
    savefig("01_class_gallery.png")

    sample = X_test[0]
    fig, ax_row = plt.subplots(1, 7, figsize=(17, 3))
    ax_row[0].imshow(sample); ax_row[0].set_title("Clean", fontweight="bold"); ax_row[0].axis("off")
    i = 1
    for name, k in BLUR_LEVELS.items():
        from src.degradation import apply_blur
        ax_row[i].imshow(apply_blur(sample, k)); ax_row[i].set_title(name, fontsize=9); ax_row[i].axis("off"); i += 1
    for name, f in LOWLIGHT_LEVELS.items():
        from src.degradation import apply_low_light
        ax_row[i].imshow(apply_low_light(sample, f)); ax_row[i].set_title(name, fontsize=9); ax_row[i].axis("off"); i += 1
    plt.suptitle(f"Degradation preview — {CLASS_NAMES[y_test[0]]} sign", y=1.05)
    savefig("02_degradation_preview.png")

    # ---------------- 2. Feature extraction ----------------
    print("\n[2/7] Extracting HOG + colour-histogram features ...")
    t0 = time.time()
    F_train = extract_features(X_train)
    F_test = extract_features(X_test)
    print(f"  Feature vector length: {F_train.shape[1]}  ({time.time()-t0:.1f}s)")

    scaler = StandardScaler().fit(F_train)
    F_train_s = scaler.transform(F_train)
    F_test_s = scaler.transform(F_test)
    joblib.dump(scaler, os.path.join(MODELS, "feature_scaler.joblib"))

    # ---------------- 3. Train models ----------------
    print("\n[3/7] Training 5 classical ML algorithms ...")
    trained, rows = train_all(F_train_s, y_train, F_test_s, y_test)
    baseline_df = pd.DataFrame(rows)
    baseline_df["Accuracy (%)"] = (baseline_df["Clean Test Accuracy"] * 100).round(2)
    baseline_df.to_csv(os.path.join(TABLES, "baseline_comparison.csv"), index=False)

    order = baseline_df.sort_values("Accuracy (%)", ascending=False)
    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(order["Algorithm"], order["Accuracy (%)"], color=sns.color_palette("viridis", len(order)))
    plt.ylabel("Clean Test Accuracy (%)"); plt.title("Baseline Accuracy — Clean Test Images")
    plt.xticks(rotation=20, ha="right"); plt.ylim(0, 110)
    for b in bars:
        h = b.get_height()
        plt.annotate(f"{h:.1f}%", (b.get_x() + b.get_width() / 2, h), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=9)
    savefig("03_baseline_accuracy.png")

    best_name = baseline_df.loc[baseline_df["Accuracy (%)"].idxmax(), "Algorithm"]
    best_model = trained[best_name]
    best_pred = best_model.predict(F_test_s)
    joblib.dump(best_model, os.path.join(MODELS, f"best_model_{best_name.replace(' ', '_')}.joblib"))

    report_df = pd.DataFrame(
        classification_report(y_test, best_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    ).T.round(3)
    report_df.to_csv(os.path.join(TABLES, "clean_classification_report.csv"))

    cm = confusion_matrix(y_test, best_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar=False)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion Matrix — {best_name} (Clean Test Images)")
    plt.xticks(rotation=45, ha="right"); plt.yticks(rotation=0)
    savefig("04_confusion_matrix_best_model.png")

    # ---------------- 4. Robustness: blur ----------------
    print("\n[4/7] Evaluating robustness under blur ...")
    blur_df, blur_preds = build_robustness_table(trained, scaler, X_test, y_test, BLUR_LEVELS, "blur")
    (blur_df * 100).round(2).to_csv(os.path.join(TABLES, "blur_robustness.csv"))

    plt.figure(figsize=(9.5, 5.5))
    for name in trained:
        plt.plot(blur_df.index, blur_df[name] * 100, marker="o", linewidth=2, label=name)
    plt.ylabel("Test Accuracy (%)"); plt.title("Accuracy vs. Blur Severity — All Algorithms")
    plt.xticks(rotation=15); plt.ylim(0, 105); plt.legend(loc="lower left"); plt.grid(True, alpha=0.4)
    savefig("05_accuracy_vs_blur.png")

    # ---------------- 5. Robustness: low-light ----------------
    print("\n[5/7] Evaluating robustness under low-light ...")
    ll_df, ll_preds = build_robustness_table(trained, scaler, X_test, y_test, LOWLIGHT_LEVELS, "lowlight")
    (ll_df * 100).round(2).to_csv(os.path.join(TABLES, "lowlight_robustness.csv"))

    plt.figure(figsize=(9.5, 5.5))
    for name in trained:
        plt.plot(ll_df.index, ll_df[name] * 100, marker="o", linewidth=2, label=name)
    plt.ylabel("Test Accuracy (%)"); plt.title("Accuracy vs. Low-Light Severity — All Algorithms")
    plt.xticks(rotation=15); plt.ylim(0, 105); plt.legend(loc="lower left"); plt.grid(True, alpha=0.4)
    savefig("06_accuracy_vs_lowlight.png")

    # ---------------- 6. Combined comparison ----------------
    print("\n[6/7] Building combined comparison ...")
    combined = pd.concat([blur_df, ll_df.drop(index="Clean")])
    combined_pct = (combined * 100).round(1)
    combined_pct.to_csv(os.path.join(TABLES, "robustness_all_algorithms.csv"))

    plt.figure(figsize=(9, 6))
    sns.heatmap(combined_pct.T, annot=True, fmt=".1f", cmap="RdYlGn", vmin=0, vmax=100, cbar_kws={"label": "Accuracy (%)"})
    plt.title("Accuracy (%) — Algorithm vs. Degradation Condition")
    plt.xlabel("Condition"); plt.ylabel("Algorithm"); plt.xticks(rotation=30, ha="right")
    savefig("07_algorithm_condition_heatmap.png")

    rank = robustness_ranking(combined_pct)
    rank.round(2).to_csv(os.path.join(TABLES, "robustness_ranking.csv"))
    plt.figure(figsize=(8, 4.5))
    plt.barh(rank.index, rank.values, color=sns.color_palette("viridis", len(rank)))
    plt.xlabel("Average Accuracy Drop from Clean (pts) — lower is more robust")
    plt.title("Overall Robustness Ranking Across All Degraded Conditions")
    plt.gca().invert_yaxis()
    savefig("08_robustness_ranking.png")

    # sample predictions under worst condition
    worst_condition = "Severe Low-Light" if ll_df.loc["Severe Low-Light"].mean() < blur_df.loc["Severe Blur"].mean() else "Severe Blur"
    if worst_condition == "Severe Low-Light":
        Xd_show = degrade_batch(X_test[:12], "lowlight", LOWLIGHT_LEVELS["Severe Low-Light"])
        pred_show = ll_preds["Severe Low-Light"][best_name][:12]
    else:
        Xd_show = degrade_batch(X_test[:12], "blur", BLUR_LEVELS["Severe Blur"])
        pred_show = blur_preds["Severe Blur"][best_name][:12]
    fig, axes = plt.subplots(2, 6, figsize=(16, 5.5))
    for i in range(12):
        ax = axes[i // 6, i % 6]; ax.imshow(Xd_show[i]); ax.axis("off")
        correct = pred_show[i] == y_test[i]
        ax.set_title(f"T:{CLASS_NAMES[y_test[i]]}\nP:{CLASS_NAMES[pred_show[i]]}", fontsize=8, color="green" if correct else "red")
    plt.suptitle(f"{best_name} predictions under {worst_condition}", y=1.03)
    savefig("09_sample_predictions_worst_condition.png")

    # ---------------- 7. Summary ----------------
    print("\n[7/7] Summary")
    blur_avg_drop = (blur_df.loc["Clean"] - blur_df.drop(index="Clean").mean()).mean() * 100
    ll_avg_drop = (ll_df.loc["Clean"] - ll_df.drop(index="Clean").mean()).mean() * 100
    harder = "low-light" if ll_avg_drop > blur_avg_drop else "blur"

    summary_lines = [
        "=" * 76,
        "SUMMARY OF FINDINGS",
        "=" * 76,
        f"Best clean-data accuracy       : {best_name} ({baseline_df['Accuracy (%)'].max():.2f}%)",
        f"Most robust under degradation  : {rank.index[0]} (avg drop {rank.iloc[0]:.2f} pts)",
        f"Least robust under degradation : {rank.index[-1]} (avg drop {rank.iloc[-1]:.2f} pts)",
        "",
        f"Averaged across all 5 algorithms, {harder.upper()} degradation causes the larger accuracy drop",
        f"(mean drop: blur = {blur_avg_drop:.2f} pts, low-light = {ll_avg_drop:.2f} pts).",
        "=" * 76,
        f"Total pipeline runtime: {time.time()-t_start:.1f}s",
    ]
    summary_text = "\n".join(summary_lines)
    print(summary_text)
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(summary_text)

    print(f"\nAll tables  -> {TABLES}/")
    print(f"All plots   -> {PLOTS}/")
    print(f"All models  -> {MODELS}/")


if __name__ == "__main__":
    main()
