# ============================================================
# IMPLEMENTASI RANDOM FOREST DAN SHAP
# Analisis Faktor Risiko Fraud pada Transaksi Perbankan Digital
# ============================================================

import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import shap


# ============================================================
# 1. KONFIGURASI AWAL
# ============================================================

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
DATA_PATH = Path("banking_transactions.csv")

OUTPUT_DIR = Path("outputs")
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "model"
SHAP_DIR = OUTPUT_DIR / "shap"

for folder in [OUTPUT_DIR, TABLE_DIR, FIGURE_DIR, MODEL_DIR, SHAP_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# ── Academic publication style ──────────────────────────────────────────────
ACADEMIC_PALETTE = [
    "#1B3A6B",   # dark navy (primary)
    "#C0392B",   # crimson  (contrast)
    "#2E86AB",   # steel blue
    "#27AE60",   # emerald green
    "#E67E22",   # amber
    "#8E44AD",   # violet
]

sns.set_theme(style="ticks", context="paper")

plt.rcParams.update({
    # Font – prefer Times New Roman (common in journals); fall back gracefully
    "font.family"       : "serif",
    "font.serif"        : ["Times New Roman", "DejaVu Serif", "serif"],
    "font.size"         : 11,
    "axes.titlesize"    : 12,
    "axes.titleweight"  : "bold",
    "axes.labelsize"    : 11,
    "axes.labelweight"  : "normal",
    "xtick.labelsize"   : 9,
    "ytick.labelsize"   : 9,
    "legend.fontsize"   : 9,
    "legend.frameon"    : True,
    "legend.framealpha" : 0.9,
    "legend.edgecolor"  : "#CCCCCC",
    # Figure
    "figure.figsize"    : (8, 5),
    "figure.facecolor"  : "white",
    "figure.dpi"        : 100,
    # Axes
    "axes.facecolor"    : "white",
    "axes.edgecolor"    : "#333333",
    "axes.linewidth"    : 0.8,
    "axes.grid"         : True,
    "grid.color"        : "#E0E0E0",
    "grid.linewidth"    : 0.5,
    "grid.linestyle"    : "--",
    # Ticks
    "xtick.direction"   : "out",
    "ytick.direction"   : "out",
    "xtick.major.width" : 0.8,
    "ytick.major.width" : 0.8,
    # Lines & patches
    "lines.linewidth"   : 1.6,
    "lines.markersize"  : 5,
    "patch.linewidth"   : 0.5,
    # Output
    "savefig.dpi"       : 300,
    "savefig.facecolor" : "white",
    "savefig.bbox"      : "tight",
    "pdf.fonttype"      : 42,
    "ps.fonttype"       : 42,
})
# ─────────────────────────────────────────────────────────────────────────────


# ============================================================
# 2. FUNGSI BANTU
# ============================================================

def save_plot(path):
    """Save current figure with publication-quality settings."""
    plt.tight_layout(pad=1.5)
    plt.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def style_axes(ax, title=None, xlabel=None, ylabel=None):
    """Apply consistent academic styling to a single Axes object."""
    if title:
        ax.set_title(title, fontweight="bold", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(0.8)
    ax.tick_params(axis="both", which="major", labelsize=9)
    return ax


def make_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def evaluate_binary_model(model_name, y_true, y_prob, threshold=0.50):
    y_pred = (y_prob >= threshold).astype(int)

    result = {
        "model": model_name,
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "average_precision_pr_auc": average_precision_score(y_true, y_prob)
    }

    return result


def make_confusion_matrix_plot(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))

    # Normalised values for colour intensity; raw counts as annotation
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    annot = np.array([
        [f"{cm[i, j]}\n({cm_norm[i, j]:.1%})" for j in range(cm.shape[1])]
        for i in range(cm.shape[0])
    ])

    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0, vmax=1,
        linewidths=0.5,
        linecolor="#DDDDDD",
        xticklabels=["Non-Fraud", "Fraud"],
        yticklabels=["Non-Fraud", "Fraud"],
        cbar_kws={"shrink": 0.75, "label": "Proportion"},
        ax=ax
    )
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Label", labelpad=6)
    ax.set_ylabel("True Label", labelpad=6)
    ax.tick_params(axis="both", labelsize=9)
    save_plot(FIGURE_DIR / filename)


def make_roc_curve_plot(y_true, y_prob, filename):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(
        fpr, tpr,
        color=ACADEMIC_PALETTE[0],
        linewidth=1.8,
        label=f"Random Forest (AUC = {roc_auc:.4f})"
    )
    ax.plot(
        [0, 1], [0, 1],
        linestyle="--", linewidth=1.0,
        color="#888888",
        label="Random Classifier"
    )
    ax.fill_between(fpr, tpr, alpha=0.08, color=ACADEMIC_PALETTE[0])
    style_axes(
        ax,
        title="Receiver Operating Characteristic (ROC) Curve",
        xlabel="False Positive Rate (1 – Specificity)",
        ylabel="True Positive Rate (Sensitivity)"
    )
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    ax.legend(loc="lower right")
    save_plot(FIGURE_DIR / filename)


def make_pr_curve_plot(y_true, y_prob, filename):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap_score = average_precision_score(y_true, y_prob)
    baseline = y_true.mean()

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(
        recall, precision,
        color=ACADEMIC_PALETTE[0],
        linewidth=1.8,
        label=f"Random Forest (AP = {ap_score:.4f})"
    )
    ax.axhline(
        baseline,
        linestyle="--", linewidth=1.0,
        color="#888888",
        label=f"Baseline (prevalence = {baseline:.4f})"
    )
    ax.fill_between(recall, precision, alpha=0.08, color=ACADEMIC_PALETTE[0])
    style_axes(
        ax,
        title="Precision–Recall Curve",
        xlabel="Recall",
        ylabel="Precision"
    )
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    ax.legend(loc="upper right")
    save_plot(FIGURE_DIR / filename)


def get_class_1_shap_values(shap_values):
    if isinstance(shap_values, list):
        return shap_values[1]

    shap_array = np.array(shap_values)

    if shap_array.ndim == 3:
        if shap_array.shape[2] == 2:
            return shap_array[:, :, 1]
        if shap_array.shape[0] == 2:
            return shap_array[1]

    return shap_array


def get_class_1_expected_value(expected_value):
    expected_array = np.array(expected_value)

    if expected_array.ndim == 0:
        return expected_value

    if len(expected_array) >= 2:
        return expected_array[1]

    return expected_array[0]


# ============================================================
# 3. LOAD DATASET
# ============================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "File banking_transactions.csv tidak ditemukan. "
        "Pastikan file berada di folder yang sama dengan script ini."
    )

df = pd.read_csv(DATA_PATH)

print("\nDataset berhasil dibaca.")
print(f"Jumlah baris: {df.shape[0]}")
print(f"Jumlah kolom: {df.shape[1]}")
print("\nKolom dataset:")
print(df.columns.tolist())


# ============================================================
# 4. AUDIT AWAL DATA
# ============================================================

target_col = "fraud_flag"
id_col = "transaction_id"

if target_col not in df.columns:
    raise ValueError("Kolom target fraud_flag tidak ditemukan di dataset.")

df[target_col] = df[target_col].astype(int)

dataset_info = pd.DataFrame({
    "kolom": df.columns,
    "tipe_data": df.dtypes.astype(str).values,
    "jumlah_unik": df.nunique().values,
    "jumlah_missing": df.isna().sum().values,
    "persen_missing": (df.isna().mean().values * 100).round(2)
})

missing_values = pd.DataFrame({
    "kolom": df.columns,
    "jumlah_missing": df.isna().sum().values,
    "persen_missing": (df.isna().mean().values * 100).round(2)
}).sort_values("jumlah_missing", ascending=False)

class_distribution = (
    df[target_col]
    .value_counts()
    .rename_axis("fraud_flag")
    .reset_index(name="jumlah")
)

class_distribution["label"] = class_distribution["fraud_flag"].map({
    0: "Non-Fraud",
    1: "Fraud"
})

class_distribution["persentase"] = (
    class_distribution["jumlah"] / len(df) * 100
).round(2)

duplicate_count = df.duplicated().sum()

duplicate_info = pd.DataFrame({
    "indikator": ["jumlah_duplikasi"],
    "nilai": [duplicate_count]
})

print("\nDistribusi target:")
print(class_distribution)


# ============================================================
# 5. EDA DASAR
# ============================================================

numeric_cols = df.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()

if target_col in numeric_cols:
    numeric_cols.remove(target_col)

if id_col in numeric_cols:
    numeric_cols.remove(id_col)

categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

binary_risk_cols = [
    "card_present_flag",
    "international_transaction_flag",
    "suspicious_ip_flag"
]

categorical_for_rate = categorical_cols + [
    col for col in binary_risk_cols if col in df.columns
]

numeric_descriptive = df[numeric_cols].describe().T
numeric_descriptive["missing"] = df[numeric_cols].isna().sum()
numeric_descriptive["skewness"] = df[numeric_cols].skew()
numeric_descriptive["kurtosis"] = df[numeric_cols].kurtosis()

mean_by_target = df.groupby(target_col)[numeric_cols].mean().T
mean_by_target.columns = ["mean_non_fraud", "mean_fraud"]
mean_by_target["selisih_mean_fraud_minus_non_fraud"] = (
    mean_by_target["mean_fraud"] - mean_by_target["mean_non_fraud"]
)
mean_by_target = mean_by_target.sort_values(
    "selisih_mean_fraud_minus_non_fraud",
    ascending=False
)

fraud_rate_tables = {}

for col in categorical_for_rate:
    temp = (
        df.groupby(col)[target_col]
        .agg(total_transaksi="count", jumlah_fraud="sum", fraud_rate="mean")
        .reset_index()
    )
    temp["fraud_rate"] = (temp["fraud_rate"] * 100).round(2)
    temp = temp.sort_values("fraud_rate", ascending=False)
    fraud_rate_tables[col] = temp


# ============================================================
# 6. VISUALISASI EDA
# ============================================================

fig, ax = plt.subplots(figsize=(6, 4))
counts = df[target_col].value_counts().sort_index()
labels_bar = ["Non-Fraud (0)", "Fraud (1)"]
bars = ax.bar(
    labels_bar,
    counts.values,
    color=[ACADEMIC_PALETTE[0], ACADEMIC_PALETTE[1]],
    width=0.5,
    edgecolor="white",
    linewidth=0.6
)
for bar, v in zip(bars, counts.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + counts.max() * 0.01,
        f"{v:,}",
        ha="center", va="bottom", fontsize=9
    )
style_axes(
    ax,
    title="Class Distribution: Fraud vs. Non-Fraud",
    xlabel="Class Label",
    ylabel="Number of Transactions"
)
ax.set_ylim(0, counts.max() * 1.12)
save_plot(FIGURE_DIR / "01_distribusi_target.png")

fig, ax = plt.subplots(figsize=(5, 5))
wedge_props = {"linewidth": 0.8, "edgecolor": "white"}
wedges, texts, autotexts = ax.pie(
    class_distribution["jumlah"],
    labels=class_distribution["label"],
    autopct="%1.2f%%",
    startangle=90,
    colors=[ACADEMIC_PALETTE[0], ACADEMIC_PALETTE[1]],
    wedgeprops=wedge_props,
    pctdistance=0.75
)
for at in autotexts:
    at.set_fontsize(9)
    at.set_color("white")
    at.set_fontweight("bold")
ax.set_title(
    "Class Proportion: Fraud vs. Non-Fraud",
    fontweight="bold", pad=10
)
save_plot(FIGURE_DIR / "02_persentase_target.png")

if len(numeric_cols) > 1:
    corr = df[numeric_cols + [target_col]].corr()

    n = len(corr)
    fig_size = max(8, n * 0.65)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    mask = np.zeros_like(corr, dtype=bool)
    mask[np.triu_indices_from(mask, k=1)] = True   # show lower triangle only
    sns.heatmap(
        corr,
        mask=mask,
        cmap="RdBu_r",
        center=0,
        vmin=-1, vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        linewidths=0.4,
        linecolor="#EEEEEE",
        square=True,
        cbar_kws={"shrink": 0.7, "label": "Pearson r"},
        ax=ax
    )
    ax.set_title("Correlation Matrix of Numeric Features", fontweight="bold", pad=10)
    ax.tick_params(axis="both", labelsize=8)
    save_plot(FIGURE_DIR / "03_heatmap_korelasi.png")

boxplot_features = [
    "transaction_amount",
    "anomaly_score",
    "device_risk_score",
    "transaction_velocity_score",
    "geo_distance_km",
    "failed_transactions_last_30d"
]

for feature in boxplot_features:
    if feature in df.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(
            data=df, x=target_col, y=feature,
            palette={"0": ACADEMIC_PALETTE[0], "1": ACADEMIC_PALETTE[1]},
            width=0.45,
            linewidth=0.8,
            flierprops={"marker": "o", "markersize": 3,
                        "markerfacecolor": "#AAAAAA", "alpha": 0.5},
            ax=ax
        )
        ax.set_xticklabels(["Non-Fraud (0)", "Fraud (1)"])
        style_axes(
            ax,
            title=f"Distribution of {feature} by Class",
            xlabel="Class Label",
            ylabel=feature.replace("_", " ").title()
        )
        save_plot(FIGURE_DIR / f"boxplot_{feature}.png")

import textwrap as _textwrap

for col in categorical_for_rate:
    rate_table = fraud_rate_tables[col]
    n_cats = len(rate_table)
    # Wider figure so horizontal labels have room
    fig_w = max(6, n_cats * 1.4)

    fig, ax = plt.subplots(figsize=(fig_w, 4.5))

    # Wrap long labels (>12 chars) to 2 lines so they stay horizontal
    raw_labels = rate_table[col].astype(str).tolist()
    wrapped_labels = [_textwrap.fill(lbl, width=12) for lbl in raw_labels]

    bars = ax.bar(
        wrapped_labels,
        rate_table["fraud_rate"],
        color=ACADEMIC_PALETTE[0],
        edgecolor="white",
        linewidth=0.6,
        width=0.55
    )
    for bar, v in zip(bars, rate_table["fraud_rate"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + rate_table["fraud_rate"].max() * 0.01,
            f"{v:.1f}%",
            ha="center", va="bottom", fontsize=8
        )
    style_axes(
        ax,
        title=f"Fraud Rate by {col.replace('_', ' ').title()}",
        xlabel=col.replace("_", " ").title(),
        ylabel="Fraud Rate (%)"
    )
    ax.set_ylim(0, rate_table["fraud_rate"].max() * 1.15)
    # Horizontal labels — no rotation needed
    ax.tick_params(axis="x", labelsize=8)
    plt.xticks(rotation=0, ha="center")
    save_plot(FIGURE_DIR / f"fraud_rate_{col}.png")


# ============================================================
# 7. PREPROCESSING DAN SPLIT DATA
# ============================================================

X = df.drop(columns=[target_col])
y = df[target_col]

if id_col in X.columns:
    X = X.drop(columns=[id_col])

numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE
)

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", make_one_hot_encoder(), categorical_features),
        ("numeric", "passthrough", numeric_features)
    ],
    remainder="drop"
)


# ============================================================
# 8. MODEL RANDOM FOREST BASELINE
# ============================================================

baseline_rf = RandomForestClassifier(
    n_estimators=300,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight="balanced"
)

baseline_pipeline = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("model", baseline_rf)
    ]
)

baseline_pipeline.fit(X_train, y_train)

baseline_prob = baseline_pipeline.predict_proba(X_test)[:, 1]
baseline_pred = (baseline_prob >= 0.50).astype(int)

baseline_metrics = pd.DataFrame([
    evaluate_binary_model(
        model_name="Random Forest Baseline",
        y_true=y_test,
        y_prob=baseline_prob,
        threshold=0.50
    )
])

baseline_report = pd.DataFrame(
    classification_report(
        y_test,
        baseline_pred,
        target_names=["Non-Fraud", "Fraud"],
        output_dict=True,
        zero_division=0
    )
).T

make_confusion_matrix_plot(
    y_true=y_test,
    y_pred=baseline_pred,
    title="Confusion Matrix Random Forest Baseline",
    filename="04_confusion_matrix_baseline.png"
)


# ============================================================
# 9. HYPERPARAMETER TUNING RANDOM FOREST
# ============================================================

tuned_rf = RandomForestClassifier(
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight="balanced"
)

tuned_pipeline = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("model", tuned_rf)
    ]
)

param_distributions = {
    "model__n_estimators": [200, 300, 500, 700],
    "model__max_depth": [None, 8, 12, 16, 20, 30],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__min_samples_leaf": [1, 2, 4, 8],
    "model__max_features": ["sqrt", "log2", None],
    "model__bootstrap": [True]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

random_search = RandomizedSearchCV(
    estimator=tuned_pipeline,
    param_distributions=param_distributions,
    n_iter=25,
    scoring="average_precision",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    random_state=RANDOM_STATE,
    return_train_score=True
)

random_search.fit(X_train, y_train)

best_model = random_search.best_estimator_
best_params = pd.DataFrame(
    list(random_search.best_params_.items()),
    columns=["parameter", "nilai"]
)

cv_results = pd.DataFrame(random_search.cv_results_)
cv_results_clean = cv_results[
    [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "mean_train_score",
        "std_train_score",
        "params"
    ]
].sort_values("rank_test_score")

tuned_prob = best_model.predict_proba(X_test)[:, 1]
tuned_pred_050 = (tuned_prob >= 0.50).astype(int)

tuned_metrics_050 = pd.DataFrame([
    evaluate_binary_model(
        model_name="Random Forest Tuned",
        y_true=y_test,
        y_prob=tuned_prob,
        threshold=0.50
    )
])

tuned_report_050 = pd.DataFrame(
    classification_report(
        y_test,
        tuned_pred_050,
        target_names=["Non-Fraud", "Fraud"],
        output_dict=True,
        zero_division=0
    )
).T

make_confusion_matrix_plot(
    y_true=y_test,
    y_pred=tuned_pred_050,
    title="Confusion Matrix Random Forest Tuned Threshold 0.50",
    filename="05_confusion_matrix_tuned_050.png"
)

make_roc_curve_plot(
    y_true=y_test,
    y_prob=tuned_prob,
    filename="06_roc_curve_tuned.png"
)

make_pr_curve_plot(
    y_true=y_test,
    y_prob=tuned_prob,
    filename="07_precision_recall_curve_tuned.png"
)


# ============================================================
# 10. THRESHOLD TUNING
# ============================================================

threshold_rows = []

for threshold in np.arange(0.10, 0.91, 0.05):
    threshold = round(float(threshold), 2)

    row = evaluate_binary_model(
        model_name="Random Forest Tuned",
        y_true=y_test,
        y_prob=tuned_prob,
        threshold=threshold
    )

    threshold_rows.append(row)

threshold_metrics = pd.DataFrame(threshold_rows)
best_threshold_row = threshold_metrics.sort_values("f1_score", ascending=False).iloc[0]
best_threshold = float(best_threshold_row["threshold"])

best_threshold_pred = (tuned_prob >= best_threshold).astype(int)

best_threshold_metrics = pd.DataFrame([
    evaluate_binary_model(
        model_name="Random Forest Tuned Best Threshold",
        y_true=y_test,
        y_prob=tuned_prob,
        threshold=best_threshold
    )
])

best_threshold_report = pd.DataFrame(
    classification_report(
        y_test,
        best_threshold_pred,
        target_names=["Non-Fraud", "Fraud"],
        output_dict=True,
        zero_division=0
    )
).T

fig, ax = plt.subplots(figsize=(7, 5))
line_styles = [
    ("precision", "Precision",  ACADEMIC_PALETTE[2], "o"),
    ("recall",    "Recall",     ACADEMIC_PALETTE[1], "s"),
    ("f1_score",  "F1-Score",   ACADEMIC_PALETTE[0], "^"),
]
for metric, label, color, marker in line_styles:
    ax.plot(
        threshold_metrics["threshold"],
        threshold_metrics[metric],
        marker=marker, markersize=4,
        color=color, linewidth=1.6,
        label=label
    )
ax.axvline(
    best_threshold,
    linestyle="--", linewidth=1.2,
    color="#555555",
    label=f"Optimal Threshold = {best_threshold:.2f}"
)
ax.fill_betweenx(
    [0, 1], best_threshold - 0.01, best_threshold + 0.01,
    alpha=0.12, color="#555555"
)
style_axes(
    ax,
    title="Threshold Optimization: Precision, Recall, and F1-Score",
    xlabel="Decision Threshold",
    ylabel="Score"
)
ax.set_xlim([0.08, 0.92])
ax.set_ylim([0, 1.05])
ax.legend(loc="best")
save_plot(FIGURE_DIR / "08_threshold_tuning.png")

make_confusion_matrix_plot(
    y_true=y_test,
    y_pred=best_threshold_pred,
    title=f"Confusion Matrix Random Forest Best Threshold {best_threshold:.2f}",
    filename="09_confusion_matrix_best_threshold.png"
)


# ============================================================
# 11. FEATURE IMPORTANCE RANDOM FOREST
# ============================================================

fitted_preprocessor = best_model.named_steps["preprocess"]
fitted_rf = best_model.named_steps["model"]

try:
    feature_names = fitted_preprocessor.get_feature_names_out()
except AttributeError:
    cat_feature_names = fitted_preprocessor.named_transformers_["categorical"].get_feature_names(categorical_features)
    feature_names = np.concatenate([cat_feature_names, numeric_features])

feature_names = [str(name) for name in feature_names]

rf_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": fitted_rf.feature_importances_
}).sort_values("importance", ascending=False)

fig, ax = plt.subplots(figsize=(8, 6))
top15_rf = rf_importance.head(15).copy()
top15_rf["feature"] = top15_rf["feature"].str.replace("_", " ").str.title()
cmap_vals = np.linspace(0.35, 0.85, len(top15_rf))
colors_rf = plt.cm.Blues(cmap_vals[::-1])
ax.barh(
    top15_rf["feature"][::-1],
    top15_rf["importance"][::-1],
    color=colors_rf,
    edgecolor="white",
    linewidth=0.5,
    height=0.65
)
for i, (val, feat) in enumerate(zip(
    top15_rf["importance"][::-1],
    top15_rf["feature"][::-1]
)):
    ax.text(val + top15_rf["importance"].max() * 0.005,
            i, f"{val:.4f}", va="center", fontsize=7.5)
style_axes(
    ax,
    title="Top 15 Features by Gini Importance (Random Forest)",
    xlabel="Mean Decrease in Impurity",
    ylabel="Feature"
)
ax.set_xlim(0, top15_rf["importance"].max() * 1.18)
save_plot(FIGURE_DIR / "10_rf_feature_importance.png")


# ============================================================
# 12. PERMUTATION IMPORTANCE
# ============================================================

perm_result = permutation_importance(
    best_model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=RANDOM_STATE,
    scoring="average_precision",
    n_jobs=-1
)

permutation_importance_table = pd.DataFrame({
    "feature": X_test.columns,
    "importance_mean": perm_result.importances_mean,
    "importance_std": perm_result.importances_std
}).sort_values("importance_mean", ascending=False)

fig, ax = plt.subplots(figsize=(8, 6))
top15_perm = permutation_importance_table.head(15).copy()
top15_perm["feature"] = top15_perm["feature"].str.replace("_", " ").str.title()
cmap_vals_p = np.linspace(0.35, 0.85, len(top15_perm))
colors_perm = plt.cm.Oranges(cmap_vals_p[::-1])
ax.barh(
    top15_perm["feature"][::-1],
    top15_perm["importance_mean"][::-1],
    xerr=top15_perm["importance_std"][::-1],
    color=colors_perm,
    edgecolor="white",
    linewidth=0.5,
    height=0.65,
    error_kw={"elinewidth": 0.8, "ecolor": "#555555", "capsize": 3}
)
style_axes(
    ax,
    title="Top 15 Features by Permutation Importance",
    xlabel="Mean Decrease in Average Precision (±SD)",
    ylabel="Feature"
)
max_val = (top15_perm["importance_mean"] + top15_perm["importance_std"]).max()
ax.set_xlim(0, max_val * 1.22)
save_plot(FIGURE_DIR / "11_permutation_importance.png")


# ============================================================
# 13. SHAP ANALYSIS
# ============================================================

X_train_transformed = fitted_preprocessor.transform(X_train)
X_test_transformed = fitted_preprocessor.transform(X_test)

X_train_transformed = pd.DataFrame(
    X_train_transformed,
    columns=feature_names,
    index=X_train.index
)

X_test_transformed = pd.DataFrame(
    X_test_transformed,
    columns=feature_names,
    index=X_test.index
)

shap_sample_size = min(1000, len(X_test_transformed))
X_shap_sample = X_test_transformed.sample(
    n=shap_sample_size,
    random_state=RANDOM_STATE
)

explainer = shap.TreeExplainer(fitted_rf)
raw_shap_values = explainer.shap_values(X_shap_sample)

shap_values_class_1 = get_class_1_shap_values(raw_shap_values)
base_value_class_1 = get_class_1_expected_value(explainer.expected_value)

shap_importance = pd.DataFrame({
    "feature": X_shap_sample.columns,
    "mean_abs_shap": np.abs(shap_values_class_1).mean(axis=0)
}).sort_values("mean_abs_shap", ascending=False)

# SHAP bar summary
plt.figure(figsize=(8, 6))
shap.summary_plot(
    shap_values_class_1,
    X_shap_sample,
    plot_type="bar",
    show=False,
    max_display=15,
    color=ACADEMIC_PALETTE[0]
)
ax_shap_bar = plt.gca()
ax_shap_bar.set_title(
    "Global Feature Importance (SHAP Mean |SHAP Value|)",
    fontweight="bold", fontsize=11, pad=8
)
ax_shap_bar.set_xlabel("Mean |SHAP Value|", fontsize=10)
ax_shap_bar.spines[["top", "right"]].set_visible(False)
ax_shap_bar.tick_params(labelsize=9)
ax_shap_bar.grid(axis="x", linestyle="--", linewidth=0.5, color="#E0E0E0")
ax_shap_bar.set_facecolor("white")
plt.gcf().set_facecolor("white")
save_plot(SHAP_DIR / "12_shap_summary_bar.png")

# SHAP beeswarm
plt.figure(figsize=(8, 6))
shap.summary_plot(
    shap_values_class_1,
    X_shap_sample,
    show=False,
    max_display=15
)
ax_shap_bee = plt.gca()
ax_shap_bee.set_title(
    "SHAP Beeswarm Plot – Feature Impact on Fraud Probability",
    fontweight="bold", fontsize=11, pad=8
)
ax_shap_bee.spines[["top", "right"]].set_visible(False)
ax_shap_bee.tick_params(labelsize=9)
ax_shap_bee.set_facecolor("white")
plt.gcf().set_facecolor("white")
save_plot(SHAP_DIR / "13_shap_beeswarm.png")

top_shap_features = shap_importance.head(3)["feature"].tolist()

for feature in top_shap_features:
    try:
        plt.figure(figsize=(7, 5))
        shap.dependence_plot(
            feature,
            shap_values_class_1,
            X_shap_sample,
            show=False,
            dot_size=8,
            alpha=0.55
        )
        ax_dep = plt.gca()
        ax_dep.set_title(
            f"SHAP Dependence Plot: {feature.replace('_', ' ').title()}",
            fontweight="bold", fontsize=11, pad=8
        )
        ax_dep.spines[["top", "right"]].set_visible(False)
        ax_dep.tick_params(labelsize=9)
        ax_dep.set_facecolor("white")
        plt.gcf().set_facecolor("white")
        save_plot(SHAP_DIR / f"shap_dependence_{feature}.png")
    except Exception as error:
        print(f"Dependence plot gagal untuk fitur {feature}: {error}")

sample_prob = fitted_rf.predict_proba(X_shap_sample)[:, 1]
sample_pred = (sample_prob >= best_threshold).astype(int)

local_result = X_shap_sample.copy()
local_result["predicted_probability_fraud"] = sample_prob
local_result["predicted_label"] = sample_pred

fraud_indices = local_result[local_result["predicted_label"] == 1].index.tolist()
non_fraud_indices = local_result[local_result["predicted_label"] == 0].index.tolist()

if len(fraud_indices) > 0:
    fraud_idx = fraud_indices[0]
else:
    fraud_idx = local_result["predicted_probability_fraud"].idxmax()

if len(non_fraud_indices) > 0:
    non_fraud_idx = non_fraud_indices[0]
else:
    non_fraud_idx = local_result["predicted_probability_fraud"].idxmin()

fraud_position = X_shap_sample.index.get_loc(fraud_idx)
non_fraud_position = X_shap_sample.index.get_loc(non_fraud_idx)

fraud_explanation = shap.Explanation(
    values=shap_values_class_1[fraud_position],
    base_values=base_value_class_1,
    data=X_shap_sample.iloc[fraud_position],
    feature_names=X_shap_sample.columns
)

non_fraud_explanation = shap.Explanation(
    values=shap_values_class_1[non_fraud_position],
    base_values=base_value_class_1,
    data=X_shap_sample.iloc[non_fraud_position],
    feature_names=X_shap_sample.columns
)

plt.figure(figsize=(9, 6))
shap.plots.waterfall(
    fraud_explanation,
    max_display=15,
    show=False
)
ax_wf1 = plt.gca()
ax_wf1.set_title(
    "SHAP Waterfall Plot – Predicted Fraud Instance",
    fontweight="bold", fontsize=11, pad=8
)
ax_wf1.tick_params(labelsize=8)
plt.gcf().set_facecolor("white")
save_plot(SHAP_DIR / "14_shap_waterfall_predicted_fraud.png")

plt.figure(figsize=(9, 6))
shap.plots.waterfall(
    non_fraud_explanation,
    max_display=15,
    show=False
)
ax_wf2 = plt.gca()
ax_wf2.set_title(
    "SHAP Waterfall Plot – Predicted Non-Fraud Instance",
    fontweight="bold", fontsize=11, pad=8
)
ax_wf2.tick_params(labelsize=8)
plt.gcf().set_facecolor("white")
save_plot(SHAP_DIR / "15_shap_waterfall_predicted_non_fraud.png")


# ============================================================
# 14. ANALISIS RINGKAS TOP SHAP
# ============================================================

top_shap_interpretation = shap_importance.head(10).copy()
top_shap_interpretation["interpretasi_umum"] = top_shap_interpretation["feature"].apply(
    lambda x: f"Fitur {x} memiliki kontribusi tinggi terhadap perubahan probabilitas fraud menurut SHAP."
)

top_rf_interpretation = rf_importance.head(10).copy()
top_rf_interpretation["interpretasi_umum"] = top_rf_interpretation["feature"].apply(
    lambda x: f"Fitur {x} sering dipakai oleh pohon keputusan Random Forest dalam proses klasifikasi."
)


# ============================================================
# 15. SIMPAN MODEL DAN HASIL PREDIKSI
# ============================================================

joblib.dump(best_model, MODEL_DIR / "best_random_forest_fraud_model.joblib")

test_predictions = X_test.copy()
test_predictions["actual_fraud_flag"] = y_test.values
test_predictions["predicted_probability_fraud"] = tuned_prob
test_predictions["predicted_fraud_threshold_050"] = tuned_pred_050
test_predictions["predicted_fraud_best_threshold"] = best_threshold_pred

test_predictions.to_csv(
    TABLE_DIR / "test_predictions.csv",
    index=False
)


# ============================================================
# 16. SIMPAN SEMUA TABEL KE EXCEL
# ============================================================

excel_path = TABLE_DIR / "fraud_rf_shap_results.xlsx"

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    dataset_info.to_excel(writer, sheet_name="01_dataset_info", index=False)
    missing_values.to_excel(writer, sheet_name="02_missing_values", index=False)
    duplicate_info.to_excel(writer, sheet_name="03_duplicate_info", index=False)
    class_distribution.to_excel(writer, sheet_name="04_class_distribution", index=False)
    numeric_descriptive.to_excel(writer, sheet_name="05_numeric_descriptive")
    mean_by_target.to_excel(writer, sheet_name="06_mean_by_target")
    
    for col, table in fraud_rate_tables.items():
        safe_name = f"rate_{col}"[:31]
        table.to_excel(writer, sheet_name=safe_name, index=False)

    baseline_metrics.to_excel(writer, sheet_name="07_baseline_metrics", index=False)
    baseline_report.to_excel(writer, sheet_name="08_baseline_report")
    best_params.to_excel(writer, sheet_name="09_best_params", index=False)
    cv_results_clean.to_excel(writer, sheet_name="10_cv_results", index=False)
    tuned_metrics_050.to_excel(writer, sheet_name="11_tuned_metrics_050", index=False)
    tuned_report_050.to_excel(writer, sheet_name="12_tuned_report_050")
    threshold_metrics.to_excel(writer, sheet_name="13_threshold_metrics", index=False)
    best_threshold_metrics.to_excel(writer, sheet_name="14_best_threshold_metric", index=False)
    best_threshold_report.to_excel(writer, sheet_name="15_best_threshold_report")
    rf_importance.to_excel(writer, sheet_name="16_rf_importance", index=False)
    permutation_importance_table.to_excel(writer, sheet_name="17_permutation_importance", index=False)
    shap_importance.to_excel(writer, sheet_name="18_shap_importance", index=False)
    top_shap_interpretation.to_excel(writer, sheet_name="19_top_shap_interpret", index=False)
    top_rf_interpretation.to_excel(writer, sheet_name="20_top_rf_interpret", index=False)


# ============================================================
# 17. CETAK RINGKASAN HASIL
# ============================================================

print("\n============================================================")
print("PROSES SELESAI")
print("============================================================")

print("\nFile output tersimpan di folder:")
print(f"- Tabel: {TABLE_DIR}")
print(f"- Grafik: {FIGURE_DIR}")
print(f"- SHAP: {SHAP_DIR}")
print(f"- Model: {MODEL_DIR}")

print("\nHasil baseline:")
print(baseline_metrics.T)

print("\nParameter terbaik:")
print(best_params)

print("\nHasil tuned threshold 0.50:")
print(tuned_metrics_050.T)

print("\nBest threshold berdasarkan F1-score:")
print(best_threshold_metrics.T)

print("\nTop 10 fitur berdasarkan SHAP:")
print(shap_importance.head(10))

print("\nTop 10 fitur berdasarkan Random Forest importance:")
print(rf_importance.head(10))

print("\nTop 10 fitur berdasarkan permutation importance:")
print(permutation_importance_table.head(10))

print("\nFile Excel utama:")
print(excel_path)

print("\nModel terbaik:")
print(MODEL_DIR / "best_random_forest_fraud_model.joblib")

print("\nSelesai. Gunakan tabel dan gambar di folder outputs untuk bagian hasil dan pembahasan jurnal.")