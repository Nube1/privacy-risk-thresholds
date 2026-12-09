"""Check that regenerated evidence matches the committed evidence up to platform arithmetic.

`git diff --exit-code` demands byte-identical output, which a rerun on another machine
cannot give: figure PDFs embed creation data, the manifest records their hashes, and
optimiser results move in the eighth or ninth significant digit. This check compares
every changed JSON file value by value with a relative and absolute tolerance, requires
every other changed text file to be identical, and lists the binary figures and the
manifest that it does not compare byte for byte.

Usage: python scripts/compare_evidence.py PATH [PATH ...]
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys

SKIPPED_SUFFIXES = (".pdf", ".png", ".svg")
SKIPPED_NAMES = ("manifest.json",)


def changed(paths: list[str]) -> list[str]:
    out = subprocess.run(["git", "diff", "--name-only", "--", *paths],
                         capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def committed(path: str) -> str:
    return subprocess.run(["git", "show", f"HEAD:{path}"], capture_output=True,
                          text=True, check=True).stdout


def close(a, b, rtol: float, atol: float, where: str, problems: list[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            problems.append(f"{where}: keys differ ({sorted(set(a) ^ set(b))[:5]})")
            return
        for key in a:
            close(a[key], b[key], rtol, atol, f"{where}/{key}", problems)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            problems.append(f"{where}: lengths {len(a)} and {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, rtol, atol, f"{where}[{i}]", problems)
    elif isinstance(a, bool) or isinstance(b, bool) or not (
            isinstance(a, (int, float)) and isinstance(b, (int, float))):
        if a != b:
            problems.append(f"{where}: {a!r} != {b!r}")
    else:
        if math.isnan(a) and math.isnan(b):
            return
        if not math.isclose(a, b, rel_tol=rtol, abs_tol=atol):
            problems.append(f"{where}: {a!r} != {b!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--atol", type=float, default=1e-8)
    args = parser.parse_args()
    problems: list[str] = []
    skipped: list[str] = []
    for path in changed(args.paths):
        if path.endswith(SKIPPED_SUFFIXES) or path.endswith(SKIPPED_NAMES):
            skipped.append(path)
            continue
        with open(path, encoding="utf-8") as handle:
            new_text = handle.read()
        old_text = committed(path)
        if path.endswith(".json"):
            close(json.loads(old_text), json.loads(new_text), args.rtol, args.atol,
                  path, problems)
        elif old_text != new_text:
            problems.append(f"{path}: text differs")
    for path in skipped:
        print(f"not compared byte for byte: {path}")
    if problems:
        print(f"{len(problems)} differences beyond tolerance:")
        for line in problems[:50]:
            print("  " + line)
        return 1
    print("regenerated evidence matches the committed evidence within tolerance")
    return 0


if __name__ == "__main__":
    sys.exit(main())
