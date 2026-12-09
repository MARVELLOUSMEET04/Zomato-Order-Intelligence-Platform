"""PyTorch neural challenger for the Part B cancellation model."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from scripts.partB_cancel import cost, threshold_sweep

ROOT = Path(__file__).resolve().parents[1]


def main():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise SystemExit(f"PyTorch is required for the neural challenger: {exc}")
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import average_precision_score, precision_score, recall_score

    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    y = train.cancelled.to_numpy().astype(np.float32)
    yt = test.cancelled.to_numpy().astype(np.float32)
    stage2 = joblib.load(ROOT / "models/cancel_pipeline.joblib")
    stage2_settings = json.loads((ROOT / "models/cancel_threshold.json").read_text(encoding="utf-8"))
    # Use the fitted feature and preprocessing steps. Never apply an optional SMOTE sampler at inference.
    features, preprocess = stage2["features"], stage2["preprocess"]
    X = preprocess.transform(features.transform(train))
    Xt = preprocess.transform(features.transform(test))
    X = X.toarray() if hasattr(X, "toarray") else X
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
    tr, va = train_test_split(np.arange(len(X)), test_size=0.2, random_state=42, stratify=y)
    class Challenger(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(n, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 1))
            for layer in self.net:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                    nn.init.zeros_(layer.bias)
        def forward(self, x):
            return self.net(x).squeeze(1)
    model = Challenger(X.shape[1])
    linear_params = X.shape[1]*64+64 + 64*32+32 + 32*1+1
    bn_params = 2*64 + 2*32
    assert linear_params + bn_params == sum(p.numel() for p in model.parameters())
    pos_weight = torch.tensor([(y[tr] == 0).sum() / (y[tr] == 1).sum()], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    loader = DataLoader(TensorDataset(torch.tensor(X[tr], dtype=torch.float32), torch.tensor(y[tr])), batch_size=256, shuffle=True)
    xv = torch.tensor(X[va], dtype=torch.float32)
    yv = y[va]
    best_ap, best_state, stale, history = -1, None, 0, []
    for epoch in range(1, 61):
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach().item() * len(yb)
        model.eval()
        with torch.no_grad():
            val_prob = torch.sigmoid(model(xv)).numpy()
        ap = average_precision_score(yv, val_prob)
        scheduler.step(ap)
        history.append((epoch, epoch_loss / len(tr), float(ap), optimizer.param_groups[0]["lr"]))
        if ap > best_ap + 1e-6:
            best_ap, best_state, stale = ap, {k: v.detach().clone() for k,v in model.state_dict().items()}, 0
        else:
            stale += 1
        if stale >= 8:
            break
    print(f'Parameters by formula and PyTorch: {linear_params + bn_params}')
    out = ROOT / "models/cancel_mlp.pt"
    torch.save(best_state, out)
    reloaded = Challenger(X.shape[1]); reloaded.load_state_dict(torch.load(out, weights_only=True)); reloaded.eval()
    with torch.no_grad():
        best_model = Challenger(X.shape[1]); best_model.load_state_dict(best_state); best_model.eval()
        logits_a, logits_b = best_model(xv), reloaded(xv)
        assert torch.max(torch.abs(logits_a-logits_b)).item() < 1e-6
        neural_prob = torch.sigmoid(reloaded(torch.tensor(Xt, dtype=torch.float32))).numpy()
        validation_prob = torch.sigmoid(logits_b).numpy()
    _, neural_threshold = threshold_sweep(yv, validation_prob)
    stage2_threshold = stage2_settings["threshold"]

    rows = []
    for name, probabilities, threshold in [
        ("Stage 2 " + type(stage2["model"]).__name__, stage2.predict_proba(test)[:, 1], stage2_threshold),
        ("Neural challenger", neural_prob, neural_threshold),
    ]:
        labels = probabilities >= threshold
        rows.append({
            "Model": name,
            "Threshold": threshold,
            "PR AUC": average_precision_score(yt, probabilities),
            "Recall": recall_score(yt, labels),
            "Precision": precision_score(yt, labels, zero_division=0),
            "Cost INR/1000": cost(yt, probabilities, threshold),
        })

    reference, neural = rows
    cost_saving = reference["Cost INR/1000"] - neural["Cost INR/1000"]
    pr_gain = neural["PR AUC"] - reference["PR AUC"]
    better_both = cost_saving > 0 and pr_gain >= 0
    recommendation = (
        "Advance the neural challenger to a prospective pilot because it improves both operating cost and ranking, "
        "and confirm that those gains justify the added explanation effort."
        if better_both else
        "Serve the Stage 2 model and retain the challenger for experimentation. "
        "The challenger has not shown both a lower operating cost and at least equal ranking quality. "
        "Stage 2 offers a more direct explanation path through logistic coefficients or tree-based explanations."
    )
    report = [
        "# Part B - Neural challenger", "",
        f"Architecture: {X.shape[1]} → 64 → 32 → 1. Both hidden linear layers use batch normalization before ReLU.",
        f"Linear parameters: {linear_params}. Batch-normalization parameters: {bn_params}. "
        f"Total by formula: {linear_params + bn_params}. Total by PyTorch: {sum(p.numel() for p in model.parameters())}.",
        "The feature transform and preprocessing were loaded from the fitted Stage 2 pipeline, as required by the brief. "
        "They were fitted on the Part A training split, including the rows later held out for neural validation. "
        "The neural optimizer saw only the neural training subset and its positive-class weight.",
        "", "## Training history", "",
        pd.DataFrame(history, columns=["Epoch", "Mean training loss", "Validation PR AUC", "Learning rate"]).to_markdown(index=False),
        "", f"Best validation PR AUC: {best_ap:.4f}. "
        + (f"Early stopping triggered at epoch {history[-1][0]} (patience 8)." if stale >= 8 else "Reached the 60-epoch cap."),
        "Checkpoint reload assertion passed at tolerance 1e-6.",
        "", "## Held-out comparison", "",
        "Both models use thresholds chosen by the same cost rule. Stage 2 uses out-of-fold training scores. "
        "The neural challenger uses scores from its validation split.",
        "", pd.DataFrame(rows).to_markdown(index=False, floatfmt=".4f"), "",
        f"Neural minus Stage 2 PR AUC is {pr_gain:+.4f}. Its cost advantage is {cost_saving:+.2f} INR per 1,000 orders. "
        f"{recommendation}", "",
    ]
    if not stage2_settings.get("xgboost_compared", False):
        report.insert(2, "**Partial run:** The supplied Stage 2 model was selected without the required XGBoost comparison.")
    (ROOT / "reports/partB_neural_challenger.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Checkpoint reload assertion passed; neural threshold={neural_threshold:.2f}")
    print(f"neural PR AUC={average_precision_score(yt, neural_prob):.4f}; epochs={history[-1][0]}; checkpoint={out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
