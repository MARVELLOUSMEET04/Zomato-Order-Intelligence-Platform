# Zomato Order Intelligence Platform

This AI/ML capstone models delivery ETA and cancellation risk on synthetic food-delivery orders. Part A creates a shared held-out split. Part B trains ETA, cancellation risk, and a neural cancellation challenger.

## Reproduce Parts A and B

Use Python 3.11 and the pinned CPU stack in `requirements.txt`. Run from the repository root in PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH='.'
.venv\Scripts\python.exe data\generate_data.py
.venv\Scripts\python.exe scripts\partA_clean_and_audit.py
.venv\Scripts\python.exe scripts\partB_eta.py
.venv\Scripts\python.exe scripts\partB_cancel.py
.venv\Scripts\python.exe scripts\partB_neural.py
```

| Step | Console result | Main evidence |
|---|---|---|
| Data generator | Raw row, duplicate, cancellation, rating, ticket and corpus counts | Generated files in `data/` |
| Part A | Cleaned rows, flags per split, NumPy/pandas differences and remaining missing cells | `reports/partA_data_audit.md` and the four split files |
| ETA | Chosen model and held-out versus baseline RMSE | `reports/partB_eta_model.md`, `experiments/experiment_log.csv` and `models/eta_pipeline.joblib` |
| Cancellation | Manual check results, winning classifier, threshold and held-out PR AUC | `reports/partB_cancel_risk.md`, the threshold sweep and the cancellation artifacts in `models/` |
| Neural challenger | Parameter count, checkpoint assertion, cost-selected threshold, held-out PR AUC and epoch count | `reports/partB_neural_challenger.md` and `models/cancel_mlp.pt` |

The generator uses seed 2026 and the training and evaluation scripts use seed 42. Shared cleaning and training features live in `src/`. Part B reads the unimputed splits so that cross-validation folds fit their own imputation. The neural challenger consumes the fitted cancellation pipeline and threshold from Stage 2.

## Reproduce Part C

With the existing Part A splits and data files in place, run from the repository root in PowerShell:

```powershell
.venv\Scripts\python.exe scripts\partC_customer_intelligence.py
```

This writes `reports/partC_customer_intelligence.md` and prints the selected cluster count, anomaly F1, recommendation RMSEs, and assertion result.

The standard ETA and cancellation commands require XGBoost. For an offline development run, append `--allow-missing-xgboost` to both commands. This generates partial reports and provisional model artifacts. Rerun the three standard Part B commands after installing the dependencies to regenerate the full results. The cancellation explanation uses SHAP TreeExplainer when available, with XGBoost's native exact TreeSHAP as the import fallback.

## Data dictionary

| Field in raw `orders.csv` | Meaning |
|---|---|
| `order_id` | Unique order identifier after deduplication |
| `customer_id` | Join key for `customers.csv` |
| `restaurant_id` | Join key for `restaurants.csv` |
| `order_ts` | Order time stored in either YYYY-MM-DD HH:MM or DD/MM/YYYY HH:MM |
| `city` | City with inconsistent case, whitespace, or the alias Bangalore |
| `items` | Number of items in the basket |
| `order_value_inr` | Basket value in INR, sometimes stored as text such as INR 1,240 |
| `distance_km` | Restaurant-to-customer distance in kilometres |
| `prep_time_min` | Kitchen preparation time in minutes |
| `rider_load` | Orders already assigned to the rider |
| `weather` | Clear, rain, heavy rain, or missing encoded as text NA |
| `payment_mode` | UPI, card, cash on delivery, or wallet |
| `promo_used` | Whether a promotion was used (0/1) |
| `delivery_time_min` | Delivery duration in minutes, the ETA target |
| `cancelled` | Cancellation outcome (0/1), the cancellation target |
| `refund_issued` | Refund indicator (0/1) recorded after the order outcome |

| File | Fields and purpose |
|---|---|
| `restaurants.csv` | Restaurant ID, cuisine, rating, mean preparation time and price tier (1–3). |
| `customers.csv` | Customer ID, city, monthly orders, average basket value, promo share and late-night share. |
| `interactions.csv` | Separate rating-panel user ID, restaurant ID and rating (1–5). Panel user IDs belong to a different population from customer IDs. |
| `tickets.csv` | Ticket ID, text and one of six support categories. |
| `help_center.json` | 18 synthetic policy documents with document IDs and text. |
| `golden_set.json` | 16 retrieval questions with expected policy document IDs. |
| `anomaly_truth.csv` | IDs of the 120 injected abnormal baskets, reserved for scoring anomaly detectors. |
| `train.csv`, `test.csv` | Cleaned stratified splits with the training-derived outlier flag and original missing values. |
| `train_imputed.csv`, `test_imputed.csv` | The same rows with missing values filled using training medians and weather mode. |
