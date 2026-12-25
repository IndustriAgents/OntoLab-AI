"""Rehash the actual inference inputs and runtime model files against the frozen manifest."""

import json
from pathlib import Path
import sys
from exclusions import check, sha


def verify_files(root, folder, qwen, mistral):
    named = {"qwen3-8b.gguf": qwen, "mistral-base.gguf": mistral}
    for kind, base in [("models", folder), ("inputs", root), ("references", folder)]:
        for line in (folder / (kind + ".sha256")).read_text().splitlines():
            value, suffix = line.split()
            check(
                ".." not in Path(suffix).parts and not Path(suffix).is_absolute(),
                "invalid path",
            )
            actual = named.get(suffix, base / suffix)
            check(sha(actual) == value, f"changed {suffix}")
    if (folder / "freeze.json").exists():
        from evaluate import signature

        check(
            signature(folder)
            == json.loads((folder / "freeze.json").read_text())["hashes"],
            "frozen method changed",
        )


if __name__ == "__main__":
    verify_files(*map(Path, sys.argv[1:]))
