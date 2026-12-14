"""Privacy-safe, process-local prediction metrics and JSONL logging."""
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock

LOG = Path(__file__).resolve().parents[1] / 'logs/predictions.jsonl'
lock = Lock()
total_predictions = 0
total_errors = 0
flags = deque(maxlen=100)
latencies_ms = []

def record(endpoint, version, prediction, confidence, latency_ms, error=False):
    global total_predictions, total_errors
    entry = {'timestamp': datetime.now(timezone.utc).isoformat(), 'model_version': version,
             'endpoint': endpoint, 'prediction': prediction, 'confidence': confidence,
             'latency_ms': latency_ms}
    with lock:
        total_predictions += 1
        total_errors += int(error)
        latencies_ms.append(latency_ms)
        if not error and endpoint == '/predict/cancel-risk':
            flags.append(int(prediction))
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(entry, allow_nan=False) + '\n')

def snapshot():
    with lock:
        return {'total_predictions': total_predictions, 'total_errors': total_errors,
                'flag_rate': sum(flags) / len(flags) if flags else None,
                'flag_samples': len(flags), 'latencies_ms': list(latencies_ms)}
