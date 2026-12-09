"""Train and evaluate the Part B ETA candidates from the Part A split."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor

from src.features import make_pipeline

ROOT = Path(__file__).resolve().parents[1]


def rmse(y, pred):
    return float(np.sqrt(mean_squared_error(y, pred)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-missing-xgboost", action="store_true", help="Generate partial results without XGBoost")
    args = parser.parse_args()
    try:
        from xgboost import XGBRegressor
    except ImportError:
        if not args.allow_missing_xgboost:
            raise
        XGBRegressor = None
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    y, yt = train.delivery_time_min, test.delivery_time_min
    freq = train.restaurant_id.value_counts().to_dict()
    tr, val = train_test_split(np.arange(len(train)), test_size=0.2, random_state=42)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    data_hash = hashlib.sha256((ROOT / "data/train.csv").read_bytes()).hexdigest()
    rows = []
    lines = ["# Part B - ETA regression", "", "Predict delivery_time_min in minutes at order time. The success criterion is test RMSE at least 30% below the training-mean baseline. Test results do not select models.", "", "Training-only restaurant frequency counts use no target and are embedded in the pipeline. Preparation time and rider load are assumed available as operational estimates at prediction time.", "", "| Excluded column | Reason |", "|---|---|", "| order_id | identifier |", "| customer_id | identifier |", "| restaurant_id | replaced by restaurant attributes and training frequency |", "| order_ts | replaced by time features |", "| delivery_time_min | target |", "| cancelled | outcome unavailable at prediction |", "| refund_issued | post-outcome leakage |", "| is_value_outlier | Part A audit flag; avoid redundant derived input |", ""]

    candidates = []

    def record(name, pipe, params, scores=None, validation_predictions=None, notes="training CV and fixed validation"):
        if scores is None:
            folds = -cross_val_score(pipe, train, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
            scores = folds.mean(), folds.std()
        if validation_predictions is None:
            pipe.fit(train.iloc[tr], y.iloc[tr])
            validation_predictions = pipe.predict(train.iloc[val])
        rows.append(dict(run_id=f"run_{len(rows)+1:02}", model=name, data_version=data_hash,
                         params_json=json.dumps(params, sort_keys=True), cv_rmse_mean=scores[0],
                         cv_rmse_std=scores[1], val_rmse=rmse(y.iloc[val], validation_predictions),
                         test_rmse=None, test_mae=None, test_r2=None, notes=notes))
        candidates.append(pipe)
        return pipe

    def record_search(name, search):
        results = search.cv_results_
        for index, params in enumerate(results["params"]):
            pipe = clone(search.estimator).set_params(**params)
            scores = -results["mean_test_score"][index], results["std_test_score"][index]
            record(name, pipe, {key.removeprefix("model__"): value for key, value in params.items()}, scores)

    record("linear", make_pipeline(LinearRegression(), freq, True), {})
    full_linear = make_pipeline(LinearRegression(), freq, True).fit(train, y)
    matrix = full_linear["preprocess"].transform(full_linear["features"].transform(train))
    matrix = matrix.toarray() if hasattr(matrix, "toarray") else matrix
    rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(matrix)), matrix]))
    assert rank == matrix.shape[1] + 1
    print(f'Linear matrix rank: {rank} of {matrix.shape[1] + 1}')
    feature_names = full_linear["preprocess"].get_feature_names_out()
    coefficients = pd.Series(full_linear["model"].coef_, index=feature_names).abs().nlargest(3).index
    lines += [f"Linear matrix rank including intercept: {rank} of {matrix.shape[1] + 1} columns.", "", "Largest linear coefficients in minutes. Numeric coefficients are per training standard deviation. Weather dummy coefficients compare with clear weather, holding other inputs fixed.", "", pd.Series(full_linear["model"].coef_, index=feature_names).loc[coefficients].to_frame("minutes per standard deviation or category contrast").to_markdown(), ""]
    knn_rows = []
    for k in range(3, 32, 2):
        record("knn", make_pipeline(KNeighborsRegressor(n_neighbors=k), freq), {"n_neighbors": k})
        knn_rows.append((k, rows[-1]["cv_rmse_mean"]))
    lines += ["## KNN five-fold CV", "", pd.DataFrame(knn_rows, columns=["k", "mean RMSE"]).to_markdown(index=False), ""]
    alphas = np.logspace(-4, 2, 8)
    for name, cls in [("ridge", Ridge), ("lasso", Lasso), ("elastic_net", ElasticNet)]:
        search = GridSearchCV(make_pipeline(cls(max_iter=20000) if name != "ridge" else cls(), freq, True), {"model__alpha": alphas}, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
        search.fit(train, y)
        alpha = float(search.best_params_["model__alpha"])
        record_search(name, search)
        lines += [f"Selected alpha for {name} by training CV: {alpha:.6g}.", ""]
        lines += [f"## {name} alpha grid", "", pd.DataFrame({"alpha": alphas, "CV RMSE": -search.cv_results_["mean_test_score"]}).to_markdown(index=False), ""]
        if name == "lasso":
            names = search.best_estimator_.named_steps["preprocess"].get_feature_names_out()
            zero = names[search.best_estimator_.named_steps["model"].coef_ == 0]
            lines += [f"Lasso set {len(zero)} coefficients to zero: {', '.join(zero)}. A zero dummy indicates no difference from its baseline. L1 regularisation can force exact zeros; Ridge's L2 penalty generally only shrinks coefficients.", ""]
    forest = record("random_forest", make_pipeline(RandomForestRegressor(n_estimators=100, min_samples_leaf=10, oob_score=True, random_state=42, n_jobs=2), freq), {"n_estimators": 100, "min_samples_leaf": 10, "oob_score": True})
    random_search = RandomizedSearchCV(
        make_pipeline(RandomForestRegressor(random_state=42, n_jobs=2), freq),
        {"model__n_estimators": [50, 75, 100, 150], "model__max_depth": [None, 8, 12, 20], "model__min_samples_leaf": [1, 5, 10, 20]},
        n_iter=20, cv=cv, random_state=42, scoring="neg_root_mean_squared_error", n_jobs=1,
    )
    random_search.fit(train, y)
    record_search("tuned_random_forest", random_search)
    lines += [f"Randomized forest search evaluated {len(random_search.cv_results_['params'])} sampled configurations; best parameters: `{random_search.best_params_}`.", ""]
    lines += [f"Forest OOB R²: {forest.named_steps['model'].oob_score_:.4f}; fixed validation R²: {r2_score(y.iloc[val], forest.predict(train.iloc[val])):.4f}.", ""]
    names = forest.named_steps["preprocess"].get_feature_names_out()
    imp = pd.Series(forest.named_steps["model"].feature_importances_, index=names).nlargest(5)
    lines += ["Impurity importance:", "", imp.to_frame("importance").to_markdown(), ""]
    perm = permutation_importance(forest, train.iloc[val], y.iloc[val], n_repeats=3, random_state=42, scoring="neg_root_mean_squared_error", n_jobs=1)
    lines += ["Permutation importance of original columns:", "", pd.Series(perm.importances_mean, index=train.columns).nlargest(5).to_frame("RMSE increase").to_markdown(), "", "The methods can disagree because correlated inputs share predictive information and impurity importance favors frequently split variables.", ""]
    if XGBRegressor is None:
        lines += ["**Partial run:** XGBoost is unavailable. Model selection excludes the required XGBoost candidate.", ""]
    else:
        xgb_params = dict(max_depth=3, learning_rate=0.05, tree_method="hist", n_jobs=2, random_state=42)
        preprocessing = make_pipeline(None, freq)[:-1].fit(train.iloc[tr], y.iloc[tr])
        x_train = preprocessing.transform(train.iloc[tr])
        x_val = preprocessing.transform(train.iloc[val])
        early_model = XGBRegressor(n_estimators=600, early_stopping_rounds=30, **xgb_params)
        early_model.fit(x_train, y.iloc[tr], eval_set=[(x_val, y.iloc[val])], verbose=False)
        iterations = early_model.best_iteration + 1
        fixed_model = XGBRegressor(n_estimators=iterations, **xgb_params)
        record("xgboost", make_pipeline(fixed_model, freq), {"n_estimators": iterations, **xgb_params},
               validation_predictions=early_model.predict(x_val),
               notes="fixed ETA validation early stopping; CV uses fixed tree count")
        lines += [f"XGBoost stopped on the fixed ETA validation split. Best iteration "
                  f"{early_model.best_iteration} (zero-based), using {iterations} trees for CV and any final refit.", ""]

    best_index = min(range(len(rows)), key=lambda index: rows[index]["cv_rmse_mean"])
    best = rows[best_index]
    final = clone(candidates[best_index])
    final.fit(train, y)
    pred = final.predict(test)
    base = DummyRegressor().fit(train, y).predict(test)
    finalrow = dict(best, run_id="FINAL", test_rmse=rmse(yt, pred), test_mae=mean_absolute_error(yt, pred), test_r2=r2_score(yt, pred), notes="selected by CV; refit on full train")
    rows.append(finalrow)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "experiments").mkdir(exist_ok=True)
    path = ROOT / "models/eta_pipeline.joblib"
    joblib.dump(final, path, compress=3)
    assert path.stat().st_size < 25_000_000
    print(f'ETA pipeline: {path.stat().st_size} bytes')
    pd.DataFrame(rows).to_csv(ROOT / "experiments/experiment_log.csv", index=False)
    residual = yt.to_numpy() - pred
    lines += ["## Final evaluation", "", f"Selected {best['model']} by CV. Baseline RMSE {rmse(yt, base):.4f}; final RMSE {rmse(yt, pred):.4f}, MAE {mean_absolute_error(yt, pred):.4f}, R² {r2_score(yt, pred):.4f}. Reduction: {100*(1-rmse(yt,pred)/rmse(yt,base)):.1f}%.", f"Residual mean {residual.mean():.4f}, standard deviation {residual.std(ddof=1):.4f} minutes.", ""]
    summary = test.assign(residual=residual, band=pd.cut(test.distance_km, [-np.inf, 3, 6, np.inf], labels=["short <=3", "medium 3-6", "long >6"]).astype(object).fillna("distance missing"))
    for col in ["city", "band"]:
        table = summary.groupby(col, observed=True).residual.agg(count="size", residual_std="std", RMSE=lambda x: np.sqrt(np.mean(x**2)))
        lines += [f"### By {col}", "", table.to_markdown(), ""]
    band_errors = summary.groupby("band", observed=True).residual.std()
    short_std, long_std = band_errors["short <=3"], band_errors["long >6"]
    widest = band_errors.idxmax()
    direction = "wider" if long_std > short_std else "no wider"
    lines += [
        f"A typical ETA misses by about {mean_absolute_error(yt, pred):.1f} minutes on average. "
        f"Residual spread is {direction} for long trips ({long_std:.2f} min) than short trips ({short_std:.2f} min), "
        "which helps determine whether distance-specific ETA ranges would be useful.",
        f"ETAs are least reliable in the '{widest}' group by residual standard deviation. "
        "Performance on synthetic orders may differ from live traffic and dispatch conditions.", "",
    ]
    lines += [f"Saved model SHA-256: `{hashlib.sha256(path.read_bytes()).hexdigest()}`; size {path.stat().st_size} bytes. Never load a model file from an untrusted source.", ""]
    (ROOT / "reports/partB_eta_model.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"ETA model: {best['model']}; test RMSE {rmse(yt, pred):.4f}; baseline {rmse(yt, base):.4f}")


if __name__ == "__main__":
    main()
