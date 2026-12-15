"""Reproduce Part E held-out fairness, segment metrics, and oversight volumes."""
import json
from pathlib import Path
import re
import subprocess
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
schemas = {
    'restaurants.csv': 'restaurant_id cuisine rating avg_prep_min price_tier',
    'customers.csv': 'customer_id city monthly_orders avg_order_value_inr promo_share late_night_share',
    'orders.csv': 'order_id customer_id restaurant_id order_ts city items order_value_inr distance_km prep_time_min rider_load weather payment_mode promo_used delivery_time_min cancelled refund_issued',
    'anomaly_truth.csv': 'order_id', 'interactions.csv': 'user_id restaurant_id rating',
    'tickets.csv': 'ticket_id text category',
}
for name, columns in schemas.items():
    assert list(pd.read_csv(ROOT / 'data' / name, nrows=0).columns) == columns.split(), name
for name, keys in {'help_center.json': {'doc_id', 'text'}, 'golden_set.json': {'question', 'expected_doc_id'}}.items():
    records = json.loads((ROOT / 'data' / name).read_text(encoding='utf-8'))
    assert records and all(set(record) == keys for record in records), name
test = pd.read_csv(ROOT / 'data/test.csv')
train = pd.read_csv(ROOT / 'data/train.csv')
threshold = json.loads((ROOT / 'models/cancel_threshold.json').read_text())['threshold']
sweep = pd.read_csv(ROOT / 'reports/partB_cancel_threshold_sweep.csv')
low = 0.50
assert np.isclose(sweep.loc[sweep.cost_per_1000.idxmin(), 'threshold'], threshold)
p = joblib.load(ROOT / 'models/cancel_pipeline.joblib').predict_proba(test)[:, 1]
eta = joblib.load(ROOT / 'models/eta_pipeline.joblib').predict(test)
y = test.cancelled.to_numpy()
flag = p >= threshold
assert np.all((p >= 0) & (p <= 1)) and 0 < low < threshold < 1

def rate(num, den):
    return f'{num}/{den} ({num/den:.4f})' if den else f'{num}/{den} (undefined)'

def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |'] + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])

fair, erows, crows, rates = [], [], [], []
for city in ['Bengaluru', 'Mumbai', 'Delhi', 'Hyderabad', 'Pune', 'Overall']:
    mask = (test.city == city).to_numpy() if city != 'Overall' else np.ones(len(test), dtype=bool)
    yy, ff = y[mask], flag[mask]
    n, pos, selected = len(yy), int(yy.sum()), int(ff.sum())
    tp = int(((yy == 1) & ff).sum()); fp = int(((yy == 0) & ff).sum())
    fair.append([city, n, pos, rate(selected,n), rate(tp,pos), rate(fp,n-pos), rate(tp,selected)])
    if city != 'Overall': rates.append((selected/n if n else np.nan, tp/pos if pos else np.nan))
    true, pred = test.delivery_time_min.to_numpy()[mask], eta[mask]
    erows.append([city,n,f'{mean_absolute_error(true,pred):.4f}',f'{np.sqrt(mean_squared_error(true,pred)):.4f}',f'{r2_score(true,pred):.4f}'])
    crows.append([city,n,pos,rate(tp,selected),rate(tp,pos),f'{average_precision_score(yy,p[mask]):.4f}' if pos else 'undefined',f'{roc_auc_score(yy,p[mask]):.4f}' if 0 < pos < n else 'undefined'])
selection = np.array([r[0] for r in rates]); tpr = np.array([r[1] for r in rates]); selection = selection[np.isfinite(selection)]; tpr = tpr[np.isfinite(tpr)]
dp = np.ptp(selection) if len(selection)>=2 else np.nan
eo = np.ptp(tpr) if len(tpr)>=2 else np.nan
ratio = selection.min()/selection.max() if len(selection) and selection.max()>0 else np.nan
bands = [(p < low), ((p >= low) & (p < threshold)), (p >= threshold)]
assert np.all(np.sum(bands, axis=0)==1)
counts = [int(x.sum()) for x in bands]; volumes = np.array(counts)*1000/len(test)
assert np.isclose(volumes.sum(),1000)
cost = lambda x: float(sweep.loc[np.isclose(sweep.threshold,x),'cost_per_1000'].iloc[0])
def history_progress():
    """Count local main commits by committer calendar date and subject words."""
    try:
        result = subprocess.run(
            ['git', 'log', '--format=%cI%x00%s%x00', 'refs/heads/main'],
            cwd=ROOT, check=True, capture_output=True, text=True, encoding='utf-8',
        )
        fields = result.stdout.split('\0')
        if not result.stdout.strip() or len(fields) < 3:
            raise ValueError('empty or malformed history')
        commits = []
        for date, subject in zip(fields[0::2], fields[1::2]):
            date = date.strip()[:10]
            if '2026-12-01' <= date <= '2026-12-20':
                commits.append((date, len(re.findall(r'\b\w+\b', subject)) >= 5))
        qualifying = [date for date, valid in commits if valid]
        days = len(set(qualifying))
        short = len(commits) - len(qualifying)
        status = 'PASS' if len(qualifying) >= 12 and days >= 8 and not short else 'PENDING'
        return status, (f'Local main: {len(qualifying)} qualifying commits across {days} '
                        f'committer calendar days, 1–20 December 2026; {short} '
                        'in-window subjects have fewer than five words. Requires at least '
                        '12 commits across 8 days; message meaningfulness requires review.')
    except (OSError, subprocess.SubprocessError, UnicodeError, ValueError):
        return 'PENDING', 'Local main history could not be verified; commit and day counts are unavailable.'

history_status, history_detail = history_progress()
rows = [[f'[0, {low:.2f})','No action',counts[0],f'{volumes[0]:.3f}','No intervention expense; missed cancellations remain possible'], [f'[{low:.2f}, {threshold:.2f})','Proactive confirmation message',counts[1],f'{volumes[1]:.3f}','Message cost per order unknown'], [f'[{threshold:.2f}, 1]','Human support call',counts[2],f'{volumes[2]:.3f}','Call cost per order unknown']]
report = f'''## Day 3: responsible AI (task 6)

### Fairness at the saved API threshold

Held-out test: {len(test)} orders; flag when probability >= {threshold:.2f}, matching the API. Each cell shows numerator/denominator (rate); selection = flags/orders, TPR = true positives/actual cancellations, FPR = false positives/actual non-cancellations, precision = true positives/flags. A zero denominator is explicitly undefined and excluded from comparisons.

{table(['City','Orders','Actual cancellations','Selection','TPR','FPR','Precision'],fair)}

Demographic parity difference (max minus min selection): **{dp:.4f}**; equal-opportunity difference (max minus min applicable TPR): **{eo:.4f}**; selection ratio (min/max): **{ratio:.4f}**, {'FLAG below 0.80' if ratio < .8 else 'not flagged at 0.80'}. These descriptive disparities do not establish discrimination or causality. Small city samples and especially few positive cases make TPR and precision unstable; one outcome can noticeably change a rate. Synthetic data and a single held-out split limit generalisation. Review uncertainty and more representative labeled data before operational use. A possible mitigation is to collect representative data and retrain/revalidate with city-level monitoring; this costs time and may change overall accuracy and false-positive/false-negative rates without guaranteeing parity.

### Privacy inventory (original generator outputs)

Pseudonymisation replaces direct identifiers with tokens while a separately held mapping or other information can reconnect them to a person. Anonymisation irreversibly removes or transforms identifying information so people are no longer reasonably identifiable, including through linkage.

The synthetic IDs below identify records or entities within this dataset and are treated conservatively as direct identifiers, even though they are not real people. Quasi-identifiers can contribute to linkage in combination; these labels are contextual rather than a guarantee of anonymity. Public synthetic policy content and fixed generator template text are non-identifying in this dataset; real free text could contain identifiers and would need separate screening.

| Generated file | Direct identifiers | Quasi-identifiers | Non-identifying |
|---|---|---|---|
| restaurants.csv | restaurant_id | cuisine, rating, avg_prep_min, price_tier | none |
| customers.csv | customer_id | city, monthly_orders, avg_order_value_inr, promo_share, late_night_share | none |
| orders.csv | order_id, customer_id, restaurant_id | order_ts, city, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used, delivery_time_min, cancelled, refund_issued | none |
| anomaly_truth.csv | order_id | none | none |
| interactions.csv | user_id, restaurant_id | rating | none |
| tickets.csv | ticket_id | none | text, category |
| help_center.json | none | none | doc_id, text |
| golden_set.json | none | none | question, expected_doc_id |

Order time, location, amount and outcomes together can single out a transaction; customer behaviour can similarly link records. Restaurant IDs identify establishments, not people; panel user IDs are separate from customer IDs. Prediction logs exclude identifiers entirely: pseudonyms enable linkage and are unnecessary for aggregate latency and error monitoring. Logs still carry timestamp, model version and prediction and therefore require access and retention controls: their combination can be linkable with external operational records. The Day 2 verification samples actual JSONL records and tests that request bodies and a secret marker are absent; see the verification log.

### Human oversight policy

The saved training out-of-fold binary cost sweep estimates INR {cost(low):,.2f} per 1,000 at {low:.2f} and INR {cost(threshold):,.2f} at {threshold:.2f}, its minimum. The lower cutoff is proposed for a pilot to reach additional orders for confirmation; it is not an optimized intervention threshold. Its binary classification cost is INR {cost(low)-cost(threshold):,.2f} per 1,000 higher in the sweep, which does not estimate the cost or benefit of contacting anyone. The middle band adds {volumes[1]:.3f} (about {volumes[1]:.0f}) messages per 1,000 held-out orders. The message budget per 1,000 orders is {volumes[1]:.3f} × cost per message; the unit cost and intervention benefits are unknown. Volumes below use held-out probabilities, not training sweep counts.

{table(['Probability','Action','Test orders','Expected per 1,000','Cost implication'],rows)}

The bands are disjoint and cover [0, 1]; unrounded volumes sum to {volumes.sum():.12f} per 1,000 (display values rounded independently). Part B's assumed false positive cost is INR 15 and false negative cost INR 120. No intervention cost or effectiveness was estimated: budget message and call volumes separately, pilot with consent and evaluate outcomes before claiming savings. The API continues to use {threshold:.2f}; the lower cutoff is a proposed human workflow, not implemented automation.

### Acceptance checklist (Part E)

| Task | Status | Evidence |
|---|---|---|
| 1 API serving and validation | PASS | Day 1 and Day 2 regression evidence below/in verification log |
| 2 Docker packaging | PENDING build | Docker unavailable; permitted local Uvicorn fallback verified |
| 3 Release gates | PASS | Passing original and intentional failing fixture, Day 2 log |
| 4 Monitoring | PASS | 200 requests, percentiles and 20 actual records, Day 2 log |
| 5 Drift | PASS | Both tables and actual bin counts, Day 2 section |
| 6 Responsible AI | PASS | Fairness, privacy, cards, decisions and oversight above |
| 7 Version control and README | {history_status} | README updated; {history_detail} |

Part F remains for later. **Author review:** interpret fairness differences, proposed mitigation, privacy classification and the operational cutoff in your own words; they are judgments based on this synthetic sample, not proven deployment outcomes.
'''
eta_card=f'''# ETA model card

**Intended use:** order-time delivery-duration estimate in minutes for operational planning; not a guarantee or sole basis for decisions affecting customers. Saved Lasso pipeline uses order-time features and training-only restaurant frequencies. Training: {len(train)} synthetic cleaned training orders; held-out test: {len(test)} orders from the Part A split. The training target is delivery_time_min; estimates assume preparation time and rider load are available at prediction time. Post-outcome fields are excluded.

## Held-out metrics by city

{table(['City','Orders','MAE (min)','RMSE (min)','R²'],erows)}

## Limitations and ethics

Synthetic distributions and a single split do not represent production conditions; sample sizes differ and city-level errors are uncertain. Errors can affect expectations unevenly, so monitor actual outcomes and segments, communicate uncertainty and allow human correction. Do not use this estimate to penalize individuals. Test data were used for evaluation, not model selection.
'''
cancel_card=f'''# Cancellation-risk model card

**Intended use:** support prioritisation using estimated cancellation risk, with human review; not automatic denial of service. Saved XGBoost pipeline uses order-time features and training-only restaurant frequencies. Training: {len(train)} synthetic cleaned training orders; held-out test: {len(test)} orders from Part A. The positive target is cancelled; post-outcome refund and delivery duration are excluded. The API flags probability >= {threshold:.2f}, selected from training out-of-fold costs.

## Held-out metrics by city

{table(['City','Orders','Actual cancellations','Precision TP/flags','Recall TP/positives','PR AUC','ROC AUC'],crows)}

See the Part E report for false-positive rates and all denominators. Scores are not guaranteed calibrated; PR AUC is average precision. Small positive counts make segment metrics unstable. Synthetic data and one split limit generalisation; labels may reflect historical conditions. False positives can cause unwanted contact and false negatives missed support; monitor groups and outcomes, validate calibration and effectiveness, and provide a human override before deployment.
'''
for path, content in [('docs/model_card_eta.md',eta_card),('docs/model_card_cancel_risk.md',cancel_card)]:
    (ROOT/path).write_text(content, encoding='utf-8')
report_path = ROOT / 'reports/partE_serving_and_responsible_ai.md'
existing = report_path.read_text(encoding='utf-8')
heading = '## Day 3: responsible AI (task 6)'
if heading in existing:
    before, remainder = existing.split(heading, 1)
    next_heading = remainder.find('\n## ')
    after = remainder[next_heading:] if next_heading >= 0 else ''
    existing = before.rstrip() + '\n\n' + report.rstrip() + '\n' + after
else:
    existing = existing.rstrip() + '\n\n' + report
report_path.write_text(existing.rstrip() + '\n', encoding='utf-8')
print(report)
print('Generated schemas verified; model cards and Part E report written; probability coverage and unrounded volumes: PASS')
