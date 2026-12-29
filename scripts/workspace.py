"""Initialize local storage and exercise the modules without provider calls."""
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
parser.add_argument("--public-data", type=Path, help="Compare bundled examples with a Data checkout")
args = parser.parse_args()
if args.public_data:
    public = args.public_data.resolve()
    fixtures = {
        "datasets/ontology-extraction/passages.jsonl": "ontology-extraction/examples/passages.jsonl",
        "datasets/ontology-extraction/schema.json": "ontology-extraction/examples/schema.json",
        "ontologies/industrial/motor.ttl": "question-bank/examples/motor.ttl",
        "benchmarks/decision-making/routes.json": "question-bank/tests/routes.json",
    }
    for key in ("bank", "answer", "escalation"):
        fixtures[f"datasets/question-bank/{key}.json"] = f"question-bank/examples/{key}.json"
        fixtures[f"schemas/{key}.schema.json"] = f"question-bank/schemas/{key}.schema.json"
    for name, copy in fixtures.items():
        path = public / name
        bundled = root / "modules" / copy
        if path.resolve() != path or bundled.resolve() != bundled:
            parser.error(f"Unexpected symlink for {name}")
        if path.read_bytes() != bundled.read_bytes():
            parser.error(f"Fixture mismatch: {name}")
    print("All ten shared fixtures match.")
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
    check = {"ontology-extraction": [sys.executable, "-E", "examples/check.py"],
             "question-bank": ["node", "tests/check.cjs"],
             "fact-checker": [sys.executable, "-B", "-m", "unittest", "-q", "test_fact_checker"]}
    subprocess.run(check[name], cwd=folder, check=True)
    if args.command == "demo":
        (data / "experiments" / name).mkdir(parents=True, exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix="demo-", dir=data / "experiments" / name))
        result = run / "results.jsonl"
        subprocess.run([sys.executable, entry, result], cwd=folder, check=True)
        print(result, flush=True)
