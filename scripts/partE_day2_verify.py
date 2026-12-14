'''Run Day 2 checks and refresh the recorded evidence.'''
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOG_HEADING = '## Part E Day 2 actual verification'
REPORT_HEADING = '## Day 2: release gates, monitoring and drift (tasks 3-5)'


METHOD = 'Each POST to either prediction route counts once in total predictions, including validation errors and exceptions; total errors counts HTTP 4xx/5xx and exceptions. Latency is middleware elapsed time through response creation for all these attempts, excluding JSONL write time; the process-local distribution is in milliseconds. The gauge is the fraction flagged among the latest 100 successful cancellation requests, with fewer used until 100 are available. Metrics reset per process and are not aggregated across workers.\n\nThe cancellation log prediction is the thresholded flag and confidence is the model’s positive-class probability, not a validated calibration guarantee. ETA confidence is null because the saved model supplies no defensible uncertainty estimate. Error records use null prediction and confidence; no request data, identifiers, support text or secrets are logged. P99 reveals tail latency that averages can hide. See the verification log for actual percentiles and 20 synthetic-request records.\n\nReference quantile edges are deduplicated, outer bins include out-of-range values, empty shares receive 1e-4, and a single numeric bin has PSI zero. Weather uses four categories including missing. All six numeric inputs are in these saved serving models.'
RETRAINING_RULE = 'Investigate significant or sustained monitored drift, including data quality and changing outcomes, before deciding whether retraining is warranted. Retrain on recent representative labeled data when the investigation confirms material degradation or a persistent distribution shift, then validate against the existing release gates before deployment.'


def run(command, expected_exit=0, required_messages=()):
    env = dict(os.environ, PYTHONPATH='.', PYTHONIOENCODING='utf-8')
    env.pop('PARTD_EVAL_CACHE', None)
    result = subprocess.run(
        [sys.executable, *command], cwd=ROOT, env=env, text=True,
        encoding='utf-8', capture_output=True,
    )
    output = result.stdout + result.stderr
    passed = result.returncode == expected_exit and all(
        message in result.stdout for message in required_messages
    )
    print(f'{command[0]}: exit {result.returncode} (expected {expected_exit})', flush=True)
    if not passed:
        print(output, flush=True)
    return result.returncode, output, passed


def refresh_section(path, heading, body):
    text = path.read_text(encoding='utf-8')
    heading_pattern = re.escape(heading).replace(r'\-', '[-–]')
    pattern = re.compile(r'^' + heading_pattern + r'\n.*?(?=^## |\Z)', re.M | re.S)
    section = heading + '\n\n' + body.rstrip() + '\n\n'
    match = pattern.search(text)
    if match:
        prefix = text[:match.start()]
        suffix = pattern.sub('', text[match.end():])
        updated = prefix + section + suffix
    else:
        updated = text.rstrip() + '\n\n' + section
    path.write_text(updated.rstrip() + '\n', encoding='utf-8')


def main():
    gate = 'mlops/pipeline_gates.py'
    original = run([gate])
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory) / 'constant_train.csv'
        pd.read_csv(ROOT / 'data/train.csv').assign(items=1).to_csv(fixture, index=False)
        failure = run(
            [gate, '--train', str(fixture)], expected_exit=1,
            required_messages=(
                "FAIL data ETA constant features: constant features: ['items']",
                "FAIL data cancellation constant features: constant features: ['items']",
            ),
        )
    drift = run(['mlops/drift.py'])
    monitoring = run(['tests/day2_monitoring_checks.py'])
    api = run(['tests/api_checks.py'])
    checks = [
        ('Original release gates', gate, original),
        ('Constant-input release gates',
         f'{gate} --train <temporary constant-items CSV>', failure),
        ('Drift comparison', 'mlops/drift.py', drift),
        ('Monitoring benchmark', 'tests/day2_monitoring_checks.py', monitoring),
        ('Day 1 API regression', 'tests/api_checks.py', api),
    ]
    log = [
        "Commands ran from the repository root with `$env:PYTHONPATH='.'`. "
        "The Part D evaluation cache was disabled. The runner created a temporary "
        "copy of the training CSV with `items=1` for the intentional failure."
    ]
    summary = ['| Check | Result | Exit code |', '|---|---|---:|']
    for label, command, (code, output, passed) in checks:
        status = 'PASS' if passed else 'FAIL'
        summary.append(f'| {label} | {status} | {code} |')
        log.append(
            f'### {label}\n\nCommand: `python {command}`\n\n'
            f'Result: **{status}**, exit code `{code}`.\n\n'
            f'```text\n{output.rstrip()}\n```'
        )
    log.append('P99 exposes slow tail requests that an average can conceal.')
    refresh_section(ROOT / 'docs/verification_log.md', LOG_HEADING, '\n\n'.join(log))
    latency = next(
        (line for line in monitoring[1].splitlines() if line.startswith('P50=')), ''
    )
    methodology = METHOD
    drift_output = drift[1].strip().replace('\nunshifted\n', '\n### Unshifted comparison\n\n')
    drift_output = drift_output.replace('\nshifted\n', '\n### Shifted comparison\n\n')
    report = '\n\n'.join(filter(None, (
        '\n'.join(summary),
        'The default minimum minority share is configurable with `--minority-min`. '
        'A lower threshold can be appropriate when a representative dataset contains '
        'a naturally rare event.',
        methodology,
        f'Benchmark latency: {latency}' if latency else '',
        drift_output,
        RETRAINING_RULE,
    )))
    refresh_section(ROOT / 'reports/partE_serving_and_responsible_ai.md', REPORT_HEADING, report)
    return 0 if all(result[2] for _, _, result in checks) else 1


if __name__ == '__main__':
    raise SystemExit(main())
