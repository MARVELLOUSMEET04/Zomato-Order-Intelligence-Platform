"""Capture the complete local workflow and checks as a reproducible text log."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    environment = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8")
    log = ROOT / "reports/partD_verification_log.md"
    log.write_text("# Part D verification log\n\nAll commands run from the repository root using `.venv`, with `$env:PYTHONPATH='.'`.\n", encoding="utf-8")
    for script in ["scripts/partD_build_index.py", "scripts/partD_build_index.py", "scripts/partD_evaluate.py", "tests/partD_checks.py"]:
        command = [sys.executable, script]
        print("RUN", script, flush=True)
        result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(result.stdout, flush=True)
        with log.open("a", encoding="utf-8") as stream:
            stream.write("\n## " + script + "\n\n```powershell\n.venv\\Scripts\\python.exe " + script.replace("/", "\\") + "\n```\n\n```text\n" + result.stdout + "\nSTDERR:\n" + result.stderr + "\nEXIT CODE: " + str(result.returncode) + "\n```\n")
        if result.returncode:
            print(result.stderr, flush=True)
            raise SystemExit(result.returncode)
    print("PASS: index rebuilt twice, full evaluation completed, checks passed; see reports/partD_verification_log.md", flush=True)


if __name__ == "__main__":
    main()
