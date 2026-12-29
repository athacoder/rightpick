"""rightpick run | show"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .study import LABELS, run, table


def main() -> None:
    parser = argparse.ArgumentParser(prog="rightpick", description=__doc__)
    parser.add_argument("todo", choices=["run", "show"])
    parser.add_argument("--data", type=Path, default=Path("data/KuaiRec 2.0/data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    for name in LABELS:
        if args.todo == "run":
            run(args.data, args.out, name)
        print(table(json.loads((args.out / f"{name}.json").read_text(encoding="utf-8"))) + "\n")
