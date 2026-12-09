# Part B - Neural challenger

Architecture: 35 → 64 → 32 → 1. Both hidden linear layers use batch normalization before ReLU.
Linear parameters: 4417. Batch-normalization parameters: 192. Total by formula: 4609. Total by PyTorch: 4609.
The feature transform and preprocessing were loaded from the fitted Stage 2 pipeline, as required by the brief. They were fitted on the Part A training split, including the rows later held out for neural validation. The neural optimizer saw only the neural training subset and its positive-class weight.

## Training history

|   Epoch |   Mean training loss |   Validation PR AUC |   Learning rate |
|--------:|---------------------:|--------------------:|----------------:|
|       1 |             1.31586  |            0.172524 |         0.001   |
|       2 |             1.16121  |            0.222111 |         0.001   |
|       3 |             1.10015  |            0.239973 |         0.001   |
|       4 |             1.06123  |            0.257433 |         0.001   |
|       5 |             1.03012  |            0.258994 |         0.001   |
|       6 |             1.00797  |            0.267401 |         0.001   |
|       7 |             0.983461 |            0.271523 |         0.001   |
|       8 |             0.968154 |            0.267371 |         0.001   |
|       9 |             0.951315 |            0.276019 |         0.001   |
|      10 |             0.93264  |            0.266951 |         0.001   |
|      11 |             0.916968 |            0.272209 |         0.001   |
|      12 |             0.906283 |            0.270346 |         0.001   |
|      13 |             0.892889 |            0.266698 |         0.0005  |
|      14 |             0.87064  |            0.266718 |         0.0005  |
|      15 |             0.864426 |            0.265515 |         0.0005  |
|      16 |             0.858976 |            0.266689 |         0.0005  |
|      17 |             0.847633 |            0.267616 |         0.00025 |

Best validation PR AUC: 0.2760. Early stopping triggered at epoch 17 (patience 8).
Checkpoint reload assertion passed at tolerance 1e-6.

## Held-out comparison

Both models use thresholds chosen by the same cost rule. Stage 2 uses out-of-fold training scores. The neural challenger uses scores from its validation split.

| Model                 |   Threshold |   PR AUC |   Recall |   Precision |   Cost INR/1000 |
|:----------------------|------------:|---------:|---------:|------------:|----------------:|
| Stage 2 XGBClassifier |      0.5700 |   0.3284 |   0.6115 |      0.2133 |       5280.1003 |
| Neural challenger     |      0.6100 |   0.2989 |   0.5478 |      0.2199 |       5474.4983 |

Neural minus Stage 2 PR AUC is -0.0294. Its cost advantage is -194.40 INR per 1,000 orders. Serve the Stage 2 model and retain the challenger for experimentation. The challenger has not shown both a lower operating cost and at least equal ranking quality. Stage 2 offers a more direct explanation path through logistic coefficients or tree-based explanations.
