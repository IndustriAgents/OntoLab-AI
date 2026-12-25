"""Initialize local storage and exercise the two modules without provider calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
modules = json.loads((root / "registry/modules.json").read_text())
parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["init", "check", "demo"])
parser.add_argument("module", choices=["all", *modules], default="all", nargs="?")
args = parser.parse_args()
data = (root / Path(os.getenv("ONTOLAB_DATA_DIR") or "../OntoLab-Data/local").expanduser()).resolve()
if data == root or root in data.parents:
    parser.error("Choose storage outside OntoLab-AI")
for name, entry in modules.items():
    if args.module not in ("all", name):
        continue
    folder = root / "modules" / name
    if args.command == "init":
        for path in ["datasets/shared", "models/base", "cache", "logs", f"models/{name}",
                     f"checkpoints/{name}", f"experiments/{name}",
                     *(f"datasets/{name}/{stage}" for stage in
                       ("raw", "processed", "annotated", "synthetic", "registry",
                        "splits/train", "splits/validation", "splits/test"))]:
            (data / path).mkdir(parents=True, exist_ok=True)
        print("Initialized", name, "under", data)
        continue
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        expected, file = line.split(maxsplit=1)
        if hashlib.sha256((folder / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Reference file changed: {file}")
    check = ([sys.executable, "-E", "examples/check.py"] if name == "ontology-extraction"
             else ["node", "tests/check.cjs"])
    subprocess.run(check, cwd=folder, check=True)
    if args.command == "demo":
        run = Path(tempfile.mkdtemp(prefix="demo-", dir=data / "experiments" / name))
        result = run / "results.jsonl"
        subprocess.run([sys.executable, entry, result], cwd=folder, check=True)
        print(result, flush=True)
