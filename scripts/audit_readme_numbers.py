"""Audit: extract the exact JSON values behind README headline numbers.

README claims (K562, 138 panel):
- CellSim full-profile +0.578, target-excl +0.167 PC1-signed
- Stock CellGemma 512: +0.352; 8192 paired n=10: +0.351
- mean_delta_global: +0.254
- co-regulation operator (other lines): +0.078 target-excl
- CellGemma+ K562 stratified N=50: +0.2282 -> +0.2807, CI [+0.0348, +0.0714]

Walks fair_head_to_head.json and unified_head_to_head_v2.json printing
every float near the claimed values with its full key path.
"""

from __future__ import annotations

import json
from pathlib import Path

BASE = Path(r"E:\models\benchmarks\pie_replogle")
CLAIMS = [0.578, 0.352, 0.351, 0.254, 0.167, 0.078, 0.2282, 0.2807, 0.0348, 0.0714]


def walk(o, path, hits):
    if isinstance(o, dict):
        for k, v in o.items():
            walk(v, f"{path}/{k}", hits)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            walk(v, f"{path}[{i}]", hits)
    elif isinstance(o, float):
        for c in CLAIMS:
            if abs(o - c) < 0.002:
                hits.append((path, o, c))


def main() -> None:
    for fname in ["fair_head_to_head.json", "unified_head_to_head_v2.json"]:
        d = json.loads((BASE / fname).read_text())
        hits = []
        walk(d, fname, hits)
        print(f"== {fname}: {len(hits)} near-claim values ==")
        for path, val, claim in hits[:25]:
            print(f"  claim~{claim}: {val:.4f} at {path}")


if __name__ == "__main__":
    main()
