"""Reference-quantile PSI and KS drift checks."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from src.features import NUMERIC

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ['items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load', 'promo_used']
CATEGORIES = ['clear', 'rain', 'heavy_rain', 'missing']

def psi(expected, actual):
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = np.where(expected == 0, 1e-4, expected)
    actual = np.where(actual == 0, 1e-4, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))

def numeric(reference, actual):
    ref, cur = reference.dropna().to_numpy(), actual.dropna().to_numpy()
    if not len(ref) or not len(cur):
        raise ValueError('numeric drift requires nonmissing values in both datasets')
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    bins = max(1, len(edges) - 1)
    if bins == 1:
        score = 0.0
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        a = np.histogram(ref, edges)[0] / len(ref)
        b = np.histogram(cur, edges)[0] / len(cur)
        score = psi(a, b)
    ks = ks_2samp(ref, cur)
    return ks.statistic, ks.pvalue, score, bins

def weather(reference, actual):
    def shares(series):
        values = series.fillna('missing')
        unexpected = set(values.unique()) - set(CATEGORIES)
        if unexpected:
            raise ValueError(f'Unexpected weather categories: {sorted(unexpected)}')
        return [float((values == category).mean()) for category in CATEGORIES]
    return psi(shares(reference), shares(actual))

def classify(value):
    return 'no drift' if value < .1 else 'monitor' if value <= .2 else 'significant drift'

def compare(reference, actual):
    rows = []
    for column in COLUMNS:
        stat, pvalue, score, bins = numeric(reference[column], actual[column])
        rows.append((column, 'model feature' if column in NUMERIC else 'not a model feature', stat, pvalue, score, bins, classify(score)))
    score = weather(reference.weather, actual.weather)
    rows.append(('weather', 'model feature', None, None, score, 4, classify(score)))
    return rows

def main():
    ref = pd.read_csv(ROOT / 'data/train.csv')
    test = pd.read_csv(ROOT / 'data/test.csv')
    shifted = test.copy()
    shifted['distance_km'] += 4
    initial = int((shifted.weather == 'heavy_rain').sum())
    target = round(len(shifted) * .25)
    candidates = shifted.index[shifted.weather.ne('heavy_rain')].to_numpy()
    if target < initial or target - initial > len(candidates):
        raise ValueError('Cannot reach target by relabeling non-heavy-rain rows')
    selected = np.random.default_rng(42).choice(candidates, target - initial, replace=False)
    missing_selected = int(shifted.loc[selected, 'weather'].isna().sum())
    shifted.loc[selected, 'weather'] = 'heavy_rain'
    print(f'rows={len(test)}, heavy_rain before={initial}, relabeled={len(selected)} (missing={missing_selected}), after={int((shifted.weather == "heavy_rain").sum())}, target={target}')
    results = []
    for title, data in [('unshifted', test), ('shifted', shifted)]:
        rows = compare(ref, data)
        results.append(rows)
        print(f'\n{title}\n| feature | serving status | KS | p-value | PSI | bins | classification |\n|---|---|---:|---:|---:|---:|---|')
        for name, serving, stat, pvalue, score, bins, status in rows:
            ks = '-' if stat is None else f'{stat:.6f}'
            p = '-' if pvalue is None else f'{pvalue:.6g}'
            print(f'| {name} | {serving} | {ks} | {p} | {score:.6f} | {bins} | {status} |')
    ok = all(row[4] <= .2 for row in results[0]) and next(row[4] for row in results[1] if row[0] == 'distance_km') > .2
    print(f'\n{"PASS" if ok else "FAIL"} expected drift classifications')
    return int(not ok)

if __name__ == '__main__':
    raise SystemExit(main())
