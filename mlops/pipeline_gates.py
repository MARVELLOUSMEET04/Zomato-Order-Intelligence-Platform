"""Release gates for the saved Part B pipelines."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error
from src.features import NUMERIC, CATEGORICAL

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=Path, default=ROOT / 'data/train.csv')
    parser.add_argument('--test', type=Path, default=ROOT / 'data/test.csv')
    parser.add_argument('--minority-min', type=float, default=.05)
    args = parser.parse_args()
    if not 0 <= args.minority_min <= .5:
        parser.error('--minority-min must be between 0 and 0.5')
    failed = False
    def check(name, passed, reason):
        nonlocal failed
        print(f"{'PASS' if passed else 'FAIL'} {name}: {reason}")
        failed |= not bool(passed)
    try:
        train, test = pd.read_csv(args.train), pd.read_csv(args.test)
        eta = joblib.load(ROOT / 'models/eta_pipeline.joblib')
        cancel = joblib.load(ROOT / 'models/cancel_pipeline.joblib')
        threshold = json.loads((ROOT / 'models/cancel_threshold.json').read_text())['threshold']
        for name, pipe in [('ETA', eta), ('cancellation', cancel)]:
            features = pipe.named_steps['features'].transform(train)
            check(f'data {name} feature count', list(features.columns) == NUMERIC + CATEGORICAL and features.shape[1] == 19, f'{features.shape[1]} engineered features (expected 19 in saved order)')
            constant = features.columns[features.nunique(dropna=False) <= 1].tolist()
            check(f'data {name} constant features', not constant, f'constant features: {constant}')
            # Check each fitted imputer before scaling/encoding, so NaNs cannot be masked downstream.
            prep = pipe.named_steps['preprocess']
            missing = 0
            for _, transformer, columns in prep.transformers_:
                if hasattr(transformer, 'named_steps'):
                    missing += int(pd.isna(transformer.named_steps['impute'].transform(features[columns])).sum())
            check(f'data {name} imputation', missing == 0, f'{missing} missing values after saved imputers')
        labels = set(train['cancelled'].dropna().unique())
        counts = train['cancelled'].value_counts(normalize=True)
        check('data binary target', labels == {0, 1} and train['cancelled'].notna().all(), f'classes={sorted(labels)}, missing={train.cancelled.isna().sum()}')
        minority = counts.min() if len(counts) == 2 else 0
        check('data minority share', minority >= args.minority_min, f'{minority:.6f} vs minimum {args.minority_min:.6f}')
        pred = eta.predict(test)
        prob = cancel.predict_proba(test)[:, 1]
        rmse = mean_squared_error(test.delivery_time_min, pred) ** .5
        baseline = mean_squared_error(test.delivery_time_min, np.full(len(test), train.delivery_time_min.mean())) ** .5
        check('model ETA RMSE', rmse <= .7 * baseline, f'RMSE={rmse:.6f}, baseline={baseline:.6f}, improvement={1-rmse/baseline:.2%}')
        check('model cancellation probabilities', np.isfinite(prob).all(), f'nonfinite={int((~np.isfinite(prob)).sum())}')
        ap = average_precision_score(test.cancelled, prob) if np.isfinite(prob).all() else float('nan')
        rate = test.cancelled.mean()
        check('model cancellation average precision', ap >= 2 * rate, f'AP={ap:.6f}, positive rate={rate:.6f}, required={2*rate:.6f}')
        check('output ETA positive', np.isfinite(pred).all() and (pred > 0).all(), f'nonpositive/nonfinite={int((~np.isfinite(pred) | (pred <= 0)).sum())}')
        flags = (prob >= threshold).astype(int)
        check('output cancellation binary', np.isfinite(prob).all() and set(np.unique(flags)) <= {0, 1}, f'labels={np.unique(flags).tolist()}, threshold={threshold}')
    except Exception as exc:
        check('execution', False, f'{type(exc).__name__}: {exc}')
    return int(failed)

if __name__ == '__main__':
    raise SystemExit(main())
