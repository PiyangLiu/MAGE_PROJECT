"""Reproduce Fig. 2a with the published binary model and the PR reference EOS."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", nargs="?", default=Path(__file__).resolve().parent, type=Path, help="Root of the MAGE thermodynamics repository")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "figure_data" / "Figure2" / "coexistence_reference_grid.csv")
    args = parser.parse_args()
    repo = args.repository.resolve()
    sys.path.insert(0, str(repo))
    from validate import load_model, reference, endpoints

    directory = repo / "models" / "binary"
    branches, tau = load_model(directory)
    pressure = np.linspace(0.55e6, 4.95e6, 45)
    temperature = np.full(len(pressure), 300.0)
    x_ref, y_ref = reference(temperature, pressure)
    x_mage, y_mage, residual = endpoints(branches, tau, temperature, pressure)[:, :3].T
    if not np.all((residual < 1e-3) & (y_mage > x_mage)):
        raise ValueError("Coexistence pressure or endpoint ordering failed")
    table = pd.DataFrame(dict(T_K=temperature, P_Pa=pressure, x_reference=x_ref,
                              y_reference=y_ref, x_MAGE=x_mage, y_MAGE=y_mage, residual_Pa=residual))
    with np.load(directory / "supports.npz") as data:
        for k, phase in enumerate(["liquid", "vapour"]):
            native_pressure = -data[f"phi{k}"] / data[f"eta{k}"][:, 0]
            table[f"nearest_{phase}_support_pressure_difference_Pa"] = np.min(
                np.abs(pressure[:, None] - native_pressure[None, :]), axis=1)
    table.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
