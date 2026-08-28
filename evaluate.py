"""
evaluate.py
------------
Robustness evaluation: runs every trained model against the clean test set
and against every blur/low-light severity, returning tidy pandas tables.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from .degradation import degrade_batch, BLUR_LEVELS, LOWLIGHT_LEVELS
from .feature_extraction import extract_features


def evaluate_all_models(trained_models, scaler, X_raw, y_true, kind, level_value, condition_name):
    """Degrade X_raw (kind/level_value), extract features, predict with every model.
    Returns (row_dict_for_table, {model_name: predictions})."""
    Xd = X_raw if kind is None else degrade_batch(X_raw, kind, level_value)
    Fd = extract_features(Xd)
    Fd_s = scaler.transform(Fd)
    row = {"Condition": condition_name}
    preds = {}
    for name, m in trained_models.items():
        pred = m.predict(Fd_s)
        preds[name] = pred
        row[name] = accuracy_score(y_true, pred)
    return row, preds


def build_robustness_table(trained_models, scaler, X_test, y_test, levels_dict, kind):
    """Runs 'Clean' + every severity in levels_dict, returns a DataFrame indexed by Condition."""
    rows = []
    preds_by_level = {}
    row, _ = evaluate_all_models(trained_models, scaler, X_test, y_test, None, None, "Clean")
    rows.append(row)
    for name, val in levels_dict.items():
        row, preds = evaluate_all_models(trained_models, scaler, X_test, y_test, kind, val, name)
        rows.append(row)
        preds_by_level[name] = preds
    df = pd.DataFrame(rows).set_index("Condition")
    return df, preds_by_level


def robustness_ranking(combined_pct_df):
    """combined_pct_df: rows=Condition (incl. 'Clean'), cols=Algorithm, values=accuracy %.
    Returns a Series of average accuracy drop from clean, sorted ascending (most robust first)."""
    degraded = combined_pct_df.drop(index="Clean")
    avg_drop = combined_pct_df.loc["Clean"] - degraded.mean()
    return avg_drop.sort_values()
