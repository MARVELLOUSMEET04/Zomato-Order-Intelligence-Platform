"""Run the Day 2 synthetic monitoring exercise."""
import json
import numpy as np
from fastapi.testclient import TestClient
from app.main import app
from mlops import monitoring

payload = {'restaurant_id': 61, 'order_ts': '2026-01-22 18:56:00', 'city': 'Hyderabad',
           'items': 3, 'order_value_inr': 566.0, 'distance_km': 3.63, 'prep_time_min': 15.9,
           'rider_load': 1.0, 'weather': 'rain', 'payment_mode': 'card', 'promo_used': 0}
# Capture only the lines produced by this exercise without deleting prior runtime logs.
monitoring.LOG.parent.mkdir(parents=True, exist_ok=True)
start_size = monitoring.LOG.stat().st_size if monitoring.LOG.exists() else 0
with TestClient(app) as client:
    for i in range(200):
        route = '/predict/eta' if i % 2 == 0 else '/predict/cancel-risk'
        response = client.post(route, json=payload)
        assert response.status_code == 200, (i, response.status_code)
    state = monitoring.snapshot()
    assert state['total_predictions'] == 200 and state['total_errors'] == 0
    assert state['flag_samples'] == 100
    latencies = state['latencies_ms']
    print('200 successful requests: 100 ETA, 100 cancellation')
    print('P50={:.6f} ms P95={:.6f} ms P99={:.6f} ms'.format(*np.percentile(latencies, [50, 95, 99])))
    print('metrics:', json.dumps({k: v for k, v in state.items() if k != 'latencies_ms'}))
    with monitoring.LOG.open('r', encoding='utf-8') as stream:
        stream.seek(start_size)
        lines = stream.readlines()
    assert len(lines) == 200
    print('20 actual JSON lines:')
    print(''.join(lines[:20]), end='')
    bad = dict(payload, items=0, secret_marker='PRIVATE_ERROR_SENTINEL')
    response = client.post('/predict/eta', json=bad)
    assert response.status_code == 422
    state = monitoring.snapshot()
    assert state['total_predictions'] == 201 and state['total_errors'] == 1 and state['flag_samples'] == 100
    with monitoring.LOG.open('r', encoding='utf-8') as stream:
        last = stream.readlines()[-1]
    assert 'PRIVATE_ERROR_SENTINEL' not in last and 'items' not in last
    error_line = json.loads(last)
    assert error_line['prediction'] is None and error_line['confidence'] is None
    print('error tracking: status=422 total_predictions=201 total_errors=1 flag_samples=100; sentinel absent: PASS')
    print('error log:', last.strip())
