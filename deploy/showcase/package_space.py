"""Stage the allowlisted files used by the public showcase."""

import argparse
from pathlib import Path
from shutil import copy2, copytree
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).resolve().parent
APP_DIRS = ("app", "frontend", "guardrails", "src", "mlops", "prompts")
APP_FILES = (
    "data/help_center.json",
    "data/restaurants.csv",
    "models/eta_pipeline.joblib",
    "models/cancel_pipeline.joblib",
    "models/cancel_threshold.json",
    "models/partD_config.json",
)


def only_source(path, names):
    extensions = {".py", ".css", ".js", ".html", ".txt"}
    return [
        name for name in names
        if name.startswith(".") or name == "__pycache__"
        or (Path(path, name).is_file() and Path(name).suffix not in extensions)
    ]


def package(output):
    output.mkdir(parents=True, exist_ok=False)
    for name in APP_DIRS:
        copytree(ROOT / name, output / name, ignore=only_source)
    for name in APP_FILES:
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy2(ROOT / name, destination)
    for name in ("Dockerfile", "requirements.txt", "showcase.py"):
        copy2(CONFIG / name, output / name)
    copy2(CONFIG / "space-readme.md", output / "README.md")


def package_gradio(output):
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as directory:
        source = Path(directory) / "source"
        package(source)
        with ZipFile(output / "dispatch_source.zip", "w", ZIP_DEFLATED) as archive:
            for name in APP_DIRS:
                for path in sorted((source / name).rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(source))
            for name in (*APP_FILES, "showcase.py"):
                archive.write(source / name, name)
    copy2(CONFIG / "space-gradio-readme.md", output / "README.md")
    copy2(CONFIG / "requirements-gradio.txt", output / "requirements.txt")
    copy2(CONFIG / "serve_space.py", output / "serve_space.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New folder for Space files")
    parser.add_argument("--gradio", action="store_true", help="Package for Gradio ZeroGPU")
    args = parser.parse_args()
    (package_gradio if args.gradio else package)(args.output.resolve())
    print(f"Space files prepared in {args.output.resolve()}")
