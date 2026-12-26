"""Recount completion and event differences on shared and unmatched admissions."""

import argparse
from pathlib import Path

import numpy as np

from expand_climb import load_arrays
from run_climb import REGIMES, dump
from task_risk_climb import compare


def analyze(output):
    groups = [{m: load_arrays(output / f"test_{regime}_{m}.npz") for m in ("outcome", "scenario128", "conditional")}
              for regime in REGIMES]
    conditional = np.concatenate([g["conditional"]["mixed"] for g in groups])
    blocks = {}
    for method in ("outcome", "scenario128"):
        reference = np.concatenate([g[method]["mixed"] for g in groups])
        admitted_a = conditional[:, 0].astype(bool)
        admitted_b = reference[:, 0].astype(bool)
        counts = {}
        for label, mask in (("both", admitted_a & admitted_b), ("conditional_only", admitted_a & ~admitted_b),
                            ("comparator_only", ~admitted_a & admitted_b), ("neither", ~admitted_a & ~admitted_b)):
            complete, events = (conditional[mask, 1:3] - reference[mask, 1:3]).sum(axis=0)
            counts[label] = {"n": int(mask.sum()), "completion_net_count": int(complete), "event_net_count": int(events)}
        blocks[method] = counts
    common_guard = "guard95"
    same_guard = None
    if all(common_guard in g[method] for g in groups for method in ("conditional", "outcome")):
        paired = [{f"{m}_{common_guard}": g[m][common_guard] for m in ("conditional", "outcome")} for g in groups]
        same_guard = compare(paired, ("conditional", "outcome"), common_guard)
    dump(output / "diagnostics.json", {"net_counts_by_admission": blocks, "common_guard95": same_guard})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    analyze(parser.parse_args().out)
