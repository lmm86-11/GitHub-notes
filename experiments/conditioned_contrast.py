"""Compute the direct secondary contrast between equal-budget sampling rules."""

from conditional_climb import DESIGN
from check_completeness import R
from expand_climb import load_arrays
from risk_matched_climb import paired
from run_climb import REGIMES, dump


if __name__ == "__main__":
    contrasts = []
    for fit in DESIGN["refits"]:
        for name in REGIMES:
            data = load_arrays(R / f"test_{fit}_{name}.npz")
            contrasts.append({"outcome": data["conditional"], "uniform": data["resampled"]})
    dump(R / "conditioned_vs_uniform.json", paired(contrasts, "uniform"))
