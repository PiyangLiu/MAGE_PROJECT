"""Generate reproducible GERG blind states without evaluating phase labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=32017605419)
    parser.add_argument("--sampling",choices=("sobol","iid"),default="iid")
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("count must be positive")
    if args.output.exists():
        parser.error(f"refusing to overwrite existing blind set: {args.output}")

    points = (np.random.default_rng(args.seed).random((args.count,4))
              if args.sampling=="iid" else
              qmc.Sobol(4, scramble=True, seed=args.seed).random(args.count))
    pressure = 1.5e6 + points[:, 0] * 8.5e6
    raw_composition = np.column_stack([
        0.35 + 0.30 * points[:, 1],
        0.10 + 0.20 * points[:, 2],
        0.15 + 0.20 * points[:, 3],
    ])
    composition = raw_composition / raw_composition.sum(axis=1, keepdims=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        pressure_Pa=pressure,
        composition=composition,
        raw_composition=raw_composition,
        source_index=np.arange(args.count, dtype=int),
        seed=np.asarray(args.seed),
        sampling=np.asarray(args.sampling),
        sample_rejection_count=np.asarray(0),
        data_role=np.asarray('independent validation generated after model selection'),
        temperature_K=np.asarray(320.0),
        phase_labels_evaluated_at_generation=np.asarray(False),
        pressure_bounds_Pa=np.asarray([1.5e6, 10.0e6]),
        raw_composition_bounds=np.asarray([
            [0.35, 0.65], [0.10, 0.30], [0.15, 0.35]
        ]),
    )
    print(json.dumps({
        "file": str(args.output.resolve()),
        "state_count": args.count,
        "seed": args.seed,
        "phase_labels_evaluated_at_generation": False,
        "pressure_MPa": [1.5, 10.0],
        "sampling": ("independent uniform random in pressure and raw composition"
                     if args.sampling=="iid" else "scrambled Sobol in pressure and raw composition"),
    }, indent=2))


if __name__ == "__main__":
    main()
