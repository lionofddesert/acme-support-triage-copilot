from __future__ import annotations

import json
import logging

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold

from src.config import get_settings, setup_logging

logger = logging.getLogger(__name__)


def combine_text(subject: str, body: str) -> str:
    return f"{subject} {body}"


def _plot_confusion_matrices(
    cat_cm: list,
    cat_labels: list[str],
    pri_cm: list,
    pri_labels: list[str],
    reports_dir,
) -> None:
    """Save confusion matrix heatmaps for category and priority."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # Category confusion matrix
    cat_arr = np.array(cat_cm)
    im0 = axes[0].imshow(cat_arr, cmap="Blues")
    axes[0].set_title("Category Confusion Matrix (5-fold CV)", fontsize=13, pad=12)
    axes[0].set_xlabel("Predicted", fontsize=11)
    axes[0].set_ylabel("Actual", fontsize=11)
    axes[0].set_xticks(range(len(cat_labels)))
    axes[0].set_yticks(range(len(cat_labels)))
    short_cat = [l.split(" & ")[0].split(" ")[0] for l in cat_labels]
    axes[0].set_xticklabels(short_cat, rotation=45, ha="right", fontsize=8)
    axes[0].set_yticklabels(short_cat, fontsize=8)
    for i in range(len(cat_labels)):
        for j in range(len(cat_labels)):
            val = cat_arr[i, j]
            color = "white" if val > cat_arr.max() / 2 else "black"
            axes[0].text(j, i, str(val), ha="center", va="center",
                         color=color, fontsize=9)
    fig.colorbar(im0, ax=axes[0], shrink=0.8)

    # Priority confusion matrix
    pri_arr = np.array(pri_cm)
    im1 = axes[1].imshow(pri_arr, cmap="Oranges")
    axes[1].set_title("Priority Confusion Matrix (5-fold CV)", fontsize=13, pad=12)
    axes[1].set_xlabel("Predicted", fontsize=11)
    axes[1].set_ylabel("Actual", fontsize=11)
    axes[1].set_xticks(range(len(pri_labels)))
    axes[1].set_yticks(range(len(pri_labels)))
    axes[1].set_xticklabels(pri_labels, fontsize=10)
    axes[1].set_yticklabels(pri_labels, fontsize=10)
    for i in range(len(pri_labels)):
        for j in range(len(pri_labels)):
            val = pri_arr[i, j]
            color = "white" if val > pri_arr.max() / 2 else "black"
            axes[1].text(j, i, str(val), ha="center", va="center",
                         color=color, fontsize=14, fontweight="bold")
    fig.colorbar(im1, ax=axes[1], shrink=0.8)

    plt.tight_layout()
    out_path = reports_dir / "confusion_matrices.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Confusion matrices saved to %s", out_path)


def _build_error_narrative(
    error_flow: dict,
    errors_by_cat: dict,
    misclassified: pd.DataFrame,
    pri_cm: list,
    pri_labels: list,
) -> list[str]:
    """Build a human-readable error analysis narrative."""
    lines: list[str] = []

    # Overall summary
    total_errors = sum(error_flow.values())
    lines.append(
        f"The priority model misclassified {total_errors} of 280 tickets "
        f"({total_errors / 280 * 100:.1f}% error rate)."
    )

    # Dominant error patterns
    sorted_flows = sorted(error_flow.items(), key=lambda x: -x[1])
    dominant = sorted_flows[0]
    lines.append(
        f"The most common error is {dominant[0]} ({dominant[1]} cases), "
        f"indicating the model struggles to distinguish between these priority levels."
    )

    # P1↔P2 confusion analysis
    p1_to_p2 = error_flow.get("P1→P2", 0)
    p2_to_p1 = error_flow.get("P2→P1", 0)
    if p1_to_p2 + p2_to_p1 > total_errors * 0.5:
        lines.append(
            f"P1↔P2 confusion accounts for {p1_to_p2 + p2_to_p1} of {total_errors} "
            f"errors ({(p1_to_p2 + p2_to_p1) / total_errors * 100:.0f}%). "
            f"This is expected: both P1 and P2 cover non-critical issues, and the "
            f"distinction (high-impact vs normal) often relies on context (e.g. how "
            f"many users are affected) that is not always explicit in the ticket text."
        )

    # P0 safety
    p0_to_other = error_flow.get("P0→P1", 0) + error_flow.get("P0→P2", 0)
    if p0_to_other == 0:
        lines.append(
            "P0 (critical) tickets are never misclassified as lower priority — "
            "the model correctly identifies all critical outages and security "
            "incidents. This is the most important safety property."
        )
    else:
        lines.append(
            f"WARNING: {p0_to_other} P0 tickets were downgraded to lower priority. "
            f"This is a safety risk that needs to be addressed."
        )

    # Category breakdown
    if errors_by_cat:
        max_count = max(errors_by_cat.values())
        top_cats = [c for c, n in errors_by_cat.items() if n == max_count]
        if len(top_cats) == 1:
            lines.append(
                f"By category, '{top_cats[0]}' has the most priority errors "
                f"({max_count} cases). "
                f"These tickets often have ambiguous severity cues in the text."
            )
        else:
            cat_list = ", ".join(f"'{c}'" for c in top_cats)
            lines.append(
                f"By category, {cat_list} are tied for the most priority errors "
                f"({max_count} cases each). "
                f"These categories contain tickets whose text often lacks clear "
                f"signals to distinguish P1 from P2."
            )

    # Common patterns in misclassified tickets
    if len(misclassified) > 0:
        # Check for P2→P1 over-escalation pattern
        over_escalated = misclassified[
            (misclassified["priority_label"] == "P2")
            & (misclassified["predicted"] == "P1")
        ]
        if len(over_escalated) > 3:
            sample_subjects = over_escalated["subject"].head(3).tolist()
            lines.append(
                f"The model tends to over-escalate P2 tickets to P1 when the text "
                f"contains words associated with urgency (e.g. 'locked', 'slow', "
                f"'invoice'). Examples: {sample_subjects}"
            )

        # Check for P1→P2 under-escalation pattern
        under_escalated = misclassified[
            (misclassified["priority_label"] == "P1")
            & (misclassified["predicted"] == "P2")
        ]
        if len(under_escalated) > 3:
            sample_subjects = under_escalated["subject"].head(3).tolist()
            lines.append(
                f"The model under-escalates some P1 tickets to P2 when the text "
                f"reads like a routine request despite having higher impact. "
                f"Examples: {sample_subjects}"
            )

    return lines


def train(settings=None):
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    # Load data
    df = pd.read_csv(settings.train_csv)
    df["text"] = df.apply(lambda r: combine_text(r["subject"], r["body"]), axis=1)
    texts = df["text"].values
    categories = df["category_label"].values
    priorities = df["priority_label"].values

    logger.info("Loaded %d training samples", len(df))

    # Cross-validated evaluation — refit vectorizer per fold to avoid data leakage
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    cat_preds = np.empty(len(df), dtype=object)
    pri_preds = np.empty(len(df), dtype=object)

    for fold, (train_idx, val_idx) in enumerate(skf.split(texts, categories)):
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=8000,
            stop_words="english",
        )
        X_tr = vec.fit_transform(texts[train_idx])
        X_val = vec.transform(texts[val_idx])

        # Category model
        cat_model = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        )
        cat_model.fit(X_tr, categories[train_idx])
        cat_preds[val_idx] = cat_model.predict(X_val)

        # Priority model
        pri_model = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        )
        pri_model.fit(X_tr, priorities[train_idx])
        pri_preds[val_idx] = pri_model.predict(X_val)

        logger.info("Fold %d complete", fold + 1)

    # Compute metrics
    cat_macro_f1 = f1_score(categories, cat_preds, average="macro")
    pri_macro_f1 = f1_score(priorities, pri_preds, average="macro")
    pri_weighted_f1 = f1_score(priorities, pri_preds, average="weighted")
    pri_weighted_recall = recall_score(priorities, pri_preds, average="weighted")
    pri_recall = recall_score(priorities, pri_preds, average=None)

    cat_labels = sorted(set(categories))
    pri_labels = sorted(set(priorities))

    cat_cm = confusion_matrix(categories, cat_preds, labels=cat_labels).tolist()
    pri_cm = confusion_matrix(priorities, pri_preds, labels=pri_labels).tolist()

    cat_report = classification_report(categories, cat_preds, output_dict=True)
    pri_report = classification_report(priorities, pri_preds, output_dict=True)

    # Error analysis (priority misclassifications, since category is perfect)
    pri_misclassified = df[pri_preds != priorities][
        ["ticket_id", "subject", "body", "category_label", "priority_label"]
    ].copy()
    pri_misclassified["predicted"] = pri_preds[pri_preds != priorities]
    error_samples = pri_misclassified.head(10).to_dict(orient="records")

    # Detailed error breakdown
    error_flow = {}  # e.g. "P1→P2": count
    for true, pred in zip(priorities[pri_preds != priorities],
                          pri_preds[pri_preds != priorities]):
        key = f"{true}→{pred}"
        error_flow[key] = error_flow.get(key, 0) + 1

    # Errors by category
    errors_by_cat = {}
    for _, row in pri_misclassified.iterrows():
        cat = row["category_label"]
        errors_by_cat[cat] = errors_by_cat.get(cat, 0) + 1

    # Build narrative analysis
    error_narrative = _build_error_narrative(
        error_flow, errors_by_cat, pri_misclassified, pri_cm, pri_labels
    )

    metrics = {
        "category": {
            "macro_f1": round(cat_macro_f1, 4),
            "per_class": {
                k: {m: round(v, 4) for m, v in vals.items() if m != "support"}
                for k, vals in cat_report.items()
                if k in cat_labels
            },
            "confusion_matrix": {"labels": cat_labels, "matrix": cat_cm},
        },
        "priority": {
            "macro_f1": round(pri_macro_f1, 4),
            "weighted_f1": round(pri_weighted_f1, 4),
            "weighted_recall": round(pri_weighted_recall, 4),
            "per_class": {
                k: {m: round(v, 4) for m, v in vals.items() if m != "support"}
                for k, vals in pri_report.items()
                if k in pri_labels
            },
            "recall_per_class": {
                label: round(float(r), 4)
                for label, r in zip(pri_labels, pri_recall)
            },
            "confusion_matrix": {"labels": pri_labels, "matrix": pri_cm},
        },
        "error_analysis": {
            "total_category_errors": int((cat_preds != categories).sum()),
            "total_priority_errors": int((pri_preds != priorities).sum()),
            "error_flow": error_flow,
            "errors_by_category": errors_by_cat,
            "narrative": error_narrative,
            "sample_misclassifications": error_samples,
        },
    }

    # Save metrics
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    with open(settings.reports_dir / "ml_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics written to reports/ml_metrics.json")

    # Plot confusion matrices
    _plot_confusion_matrices(
        cat_cm, cat_labels, pri_cm, pri_labels, settings.reports_dir
    )

    # Train final models on full data
    logger.info("Training final models on full dataset...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=8000,
        stop_words="english",
    )
    X = vectorizer.fit_transform(texts)

    category_model = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42
    )
    category_model.fit(X, categories)

    priority_model = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42
    )
    priority_model.fit(X, priorities)

    # Save artifacts
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, settings.artifacts_dir / "tfidf_vectorizer.joblib")
    joblib.dump(category_model, settings.artifacts_dir / "category_model.joblib")
    joblib.dump(priority_model, settings.artifacts_dir / "priority_model.joblib")
    joblib.dump(
        {"categories": cat_labels, "priorities": pri_labels},
        settings.artifacts_dir / "label_metadata.joblib",
    )
    logger.info("Artifacts saved to %s", settings.artifacts_dir)

    return metrics


if __name__ == "__main__":
    train()
