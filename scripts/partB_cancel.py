"""Leakage-safe cancellation model comparison and cost-based threshold selection."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text

from src.features import make_pipeline

ROOT = Path(__file__).resolve().parents[1]


def cost(y, p, threshold):
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    return 1000 * (120 * fn + 15 * fp) / len(y)


def threshold_sweep(y, probabilities):
    sweep = pd.DataFrame({"threshold": np.arange(5, 96) / 100})
    sweep["cost_per_1000"] = [cost(y, probabilities, threshold) for threshold in sweep.threshold]
    return sweep, float(sweep.loc[sweep.cost_per_1000.idxmin(), "threshold"])


def tree_explanations(pipe, test):
    from xgboost import DMatrix

    features = pipe[:-1].transform(test)
    model = pipe["model"]
    raw = model.predict(features, output_margin=True)
    ordered = np.argsort(raw, kind="stable")
    chosen = [("Highest risk", ordered[-1]), ("Median risk", ordered[len(ordered) // 2]), ("Lowest risk", ordered[0])]
    try:
        import shap
    except ImportError:
        # XGBoost implements exact TreeSHAP natively, including the bias column.
        native = model.get_booster().predict(DMatrix(features), pred_contribs=True)
        values, base = native[:, :-1], native[:, -1]
        method = "XGBoost native exact TreeSHAP"
    else:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(features, check_additivity=False)
        base = np.full(len(test), float(np.asarray(explainer.expected_value).item()))
        method = "SHAP TreeExplainer"
    names = pipe["preprocess"].get_feature_names_out()
    top = pd.Series(np.abs(values).mean(axis=0), index=names).nlargest(5)
    lines = [
        f"## {method}", "", "Global importance across held-out orders, in log-odds units.", "",
        top.to_frame("Mean absolute SHAP value").to_markdown(), "",
    ]
    for label, index in chosen:
        np.testing.assert_allclose(base[index] + values[index].sum(), raw[index], rtol=0, atol=1e-4)
        signed = pd.Series(values[index], index=names)
        largest = signed.loc[signed.abs().nlargest(3).index]
        effects = [
            f"{name.removeprefix('numeric__').removeprefix('categorical__')} "
            f"{'raises' if value >= 0 else 'lowers'} the risk score"
            for name, value in largest.items()
        ]
        lines += [
            f"### {label} (order {test.iloc[index].order_id})", "",
            f"Base margin {base[index]:.6f}. Base plus contributions {base[index] + values[index].sum():.6f}; "
            f"model margin {raw[index]:.6f}. Additivity assertion passed.", "",
            largest.to_frame("Signed SHAP contribution").to_markdown(), "",
            f"For this order the model attributes the largest changes to these inputs: {', '.join(effects)}.", "",
        ]
        print(f"TreeSHAP additivity passed for {label.lower()} order {test.iloc[index].order_id}")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-missing-xgboost", action="store_true", help="Generate partial results without XGBoost")
    args = parser.parse_args()
    train, test = (pd.read_csv(ROOT / f"data/{name}.csv") for name in ("train", "test"))
    y, yt = train.cancelled, test.cancelled
    freq = train.restaurant_id.value_counts().to_dict()
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    candidates = {
        "logistic": make_pipeline(LogisticRegression(), freq, True),
        "weighted logistic": make_pipeline(LogisticRegression(class_weight="balanced"), freq, True),
        "weighted random forest": make_pipeline(RandomForestClassifier(n_estimators=50, min_samples_leaf=10, class_weight="balanced", n_jobs=2, random_state=42), freq),
    }
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    base = candidates["logistic"]
    candidates["SMOTE logistic"] = ImbPipeline([
        ("features", base["features"]), ("preprocess", base["preprocess"]),
        ("smote", SMOTE(random_state=42)), ("model", base["model"]),
    ])
    try:
        from xgboost import XGBClassifier
    except ImportError:
        if not args.allow_missing_xgboost:
            raise
    else:
        candidates["XGBoost"] = make_pipeline(
            XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
                          scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
                          tree_method="hist", n_jobs=2, random_state=42),
            freq,
        )
    scores = []
    for name, pipe in candidates.items():
        result = cross_validate(pipe, train, y, cv=cv, scoring={"precision": "precision", "recall": "recall", "f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"}, n_jobs=1)
        scores.append({"model": name, **{metric: np.mean(result[f"test_{metric}"]) for metric in ["precision", "recall", "f1", "pr_auc", "roc_auc"]}, "pr_auc_std": np.std(result["test_pr_auc"])})
    scores = pd.DataFrame(scores).sort_values("pr_auc", ascending=False)
    winner = scores.iloc[0]["model"]
    pipe = candidates[winner]
    oof = cross_val_predict(pipe, train, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    sweep, threshold = threshold_sweep(y, oof)
    pipe.fit(train, y)
    p = pipe.predict_proba(test)[:, 1]
    lines = ["# Part B - Cancellation risk", "", f"Positive means cancelled. Training counts: {y.value_counts().sort_index().to_dict()}; test counts: {yt.value_counts().sort_index().to_dict()}. Never-cancel accuracy: {(yt == 0).mean():.4f}; no-skill PR AUC: {yt.mean():.4f}.", "Accuracy is dominated by completed orders. ROC AUC can appear favorable despite many false positives; PR AUC focuses on the rare positive class.", "", "## Training cross-validation", "", scores.to_markdown(index=False), "", f"Selected {winner} by mean training-fold PR AUC. Top-two difference {scores.iloc[0].pr_auc-scores.iloc[1].pr_auc:.4f}; top fold standard deviation {scores.iloc[0].pr_auc_std:.4f}.", "", "SMOTE, when available, runs inside the training fold after preprocessing. The test set is never resampled.", ""]
    for name in ["logistic", "weighted logistic"]:
        fitted = clone(candidates[name]).fit(train, y)
        prob = fitted.predict_proba(test)[:, 1]
        pred = fitted.predict(test)
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        assert np.allclose([precision, recall, f1], [precision_score(yt, pred, zero_division=0), recall_score(yt, pred, zero_division=0), f1_score(yt, pred, zero_division=0)])
        print(f"{name} manual precision, recall and F1 assertions passed")
        lines += [f"{name} at 0.5: confusion matrix {[[int(tn), int(fp)], [int(fn), int(tp)]]}; precision {precision:.4f}, recall {recall:.4f}, F1 {f1:.4f}. Manual metric assertions passed.", "", pd.DataFrame({"probability": prob[:5], "class": pred[:5]}).to_markdown(index=False), ""]
    for t in [threshold, 0.5]:
        labels = p >= t
        lines += [f"Threshold {t:.2f}: confusion matrix {confusion_matrix(yt, labels).tolist()}, precision {precision_score(yt, labels, zero_division=0):.4f}, recall {recall_score(yt, labels, zero_division=0):.4f}, F1 {f1_score(yt, labels, zero_division=0):.4f}, cost INR {cost(yt, p, t):.2f} per 1,000.", ""]
    leak = LogisticRegression().fit(train[["refund_issued", "delivery_time_min"]], y)
    lines += [f"Leakage demonstration ROC AUC: {roc_auc_score(yt, leak.predict_proba(test[['refund_issued', 'delivery_time_min']])[:, 1]):.4f}. Refund and delivery duration are post-outcome fields and are excluded from the production feature set.", "", "## Interpretable tree", ""]
    tree_gaps = {}
    for name, model in [("unpruned", DecisionTreeClassifier(random_state=42)), ("pruned", DecisionTreeClassifier(max_depth=4, min_samples_leaf=30, random_state=42))]:
        tree = make_pipeline(model, freq).fit(train, y)
        root = 1 - sum((y.value_counts(normalize=True) ** 2))
        assert abs(root - tree["model"].tree_.impurity[0]) < 1e-9
        train_ap = average_precision_score(y, tree.predict_proba(train)[:, 1])
        test_ap = average_precision_score(yt, tree.predict_proba(test)[:, 1])
        tree_gaps[name] = train_ap - test_ap
        lines += [f"{name}: train PR AUC {train_ap:.4f}; test PR AUC {test_ap:.4f}. "
                  f"Root Gini assertion passed ({root:.6f}).", ""]
        print(f"{name} root Gini assertion passed: {root:.6f}")
        if name == "pruned":
            lines += ["```", export_text(tree["model"], feature_names=list(tree["preprocess"].get_feature_names_out()), max_depth=4), "```", ""]
    ap = average_precision_score(yt, p)
    near_tie = scores.iloc[0].pr_auc - scores.iloc[1].pr_auc < scores.iloc[0].pr_auc_std
    lines += [
        f"The train-minus-test PR AUC gap changed from {tree_gaps['unpruned']:.4f} to {tree_gaps['pruned']:.4f} with pruning.",
        f"Selected model held-out PR AUC: {ap:.4f}.",
        f"The top two CV results {'are' if near_tie else 'are not'} a near-tie using one top-model fold standard deviation.",
        "", "## Leakage register", "",
        "| Excluded field | Reason |", "|---|---|",
        "| order_id, customer_id | Raw identifiers |",
        "| restaurant_id, order_ts | Replaced by restaurant and time features |",
        "| is_value_outlier | Audit flag omitted from model inputs |",
        "| cancelled | Target |",
        "| refund_issued | Recorded after the outcome |",
        "| delivery_time_min | Observed after the order-time decision |", "",
        "Preparation time and rider load are retained as order-time operational estimates.", "",
    ]
    if "XGBoost" in candidates:
        explain_pipe = pipe if winner == "XGBoost" else clone(candidates["XGBoost"]).fit(train, y)
        lines += tree_explanations(explain_pipe, test)
    else:
        lines.insert(2, "**Partial run:** XGBoost is unavailable. The comparison excludes XGBoost and TreeSHAP.")
    (ROOT / "models").mkdir(exist_ok=True)
    artifact = ROOT / "models/cancel_pipeline.joblib"
    joblib.dump(pipe, artifact, compress=3)
    assert artifact.stat().st_size < 25_000_000
    (ROOT / "models/cancel_threshold.json").write_text(
        json.dumps({"threshold": threshold, "source": "training out-of-fold business cost",
                    "false_negative_cost": 120, "false_positive_cost": 15,
                    "xgboost_compared": "XGBoost" in candidates}, indent=2) + "\n", encoding="utf-8"
    )
    sweep.to_csv(ROOT / "reports/partB_cancel_threshold_sweep.csv", index=False)
    (ROOT / "reports/partB_cancel_risk.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Selected {winner}; threshold {threshold:.2f}; test PR AUC {average_precision_score(yt, p):.4f}")


if __name__ == "__main__":
    main()
