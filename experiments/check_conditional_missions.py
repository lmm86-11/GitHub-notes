"""Verify frozen settings, paired outcomes, and stored execution traces for E13."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from climb_model import BATTERY_FLOOR_WH
from conditional_missions import FIELDS, METHODS, case_seeds, freeze, read, recorded_protocol, summarize
from expand_climb import load_arrays
from risk_matched_climb import fingerprint
from run_climb import REGIMES, dump
from task_risk_climb import PROTOCOL


def check_traces(path, shard, n):
    by_case = {}
    with gzip.open(path, "rt", encoding="ascii", newline="") as stream:
        for row in csv.DictReader(stream):
            by_case.setdefault((row["arm"], int(row["block"])), []).append(row)
    for arm, values in shard.items():
        if arm in ("mixed", "assigned_arm", "policy_sha256"):
            continue
        assert values.shape == (n, len(FIELDS))
        for idx, record in enumerate(values):
            steps = by_case.pop((arm, idx), [])
            if arm == "reject":
                assert not steps and not record.any()
                continue
            assert [int(x["step"]) for x in steps] == list(range(len(steps)))
            assert steps
            active = [x["executed"] == "True" for x in steps]
            last = steps[-1]["status"]
            assert record[0] == 1
            assert record[1] == (last == "success")
            assert record[2] == (last in ("battery", "corridor", "physical_limit"))
            assert record[2] == (record[3] or record[4])
            assert record[5] == any(a and int(x["choice"]) < 0 for a, x in zip(active, steps))
            assert record[6] == (last == "no_backup")
            assert record[7] == any(active) == (float(steps[-1]["elapsed_s"]) > 0)
            assert record[8] == (float(steps[-1]["min_energy_wh"]) < BATTERY_FLOOR_WH)
            assert record[9] == (float(steps[-1]["peak_cross_track_m"]) > float(steps[-1]["half_width_m"]))
            assert record[3] == (record[8] or record[9])
    assert not by_case


def run(previous, completeness, output):
    assert recorded_protocol(previous, completeness) == read(output / "protocol.json")
    old = read(completeness / "mission-disjoint/mission_calibration_protocol.json")
    for stage in ("calibration", "test"):
        assert old[f"{stage}_seed"] == PROTOCOL[f"{stage}_seed"]
        assert old[f"{stage}_per_regime"] == PROTOCOL[f"{stage}_per_regime"]
    for key in ("fit_seed", "sensor_offset", "step_coin_offset", "launch_coin_offset", "regime_stride", "risk_target",
                "test_equivalence_margin", "guard_quantiles"):
        assert old[key] == PROTOCOL[key]

    def cohort(stage):
        return [{m: load_arrays(output / f"{stage}_{r}_{m}.npz") for m in METHODS} for r in REGIMES]

    frozen = read(output / "policies.json")
    assert freeze(cohort("calibration")) == frozen
    groups = cohort("test")
    n = PROTOCOL["test_per_regime"]
    for i, (r, group) in enumerate(zip(REGIMES, groups)):
        coin = np.random.default_rng(case_seeds("test", i)[3]).random(n)
        for method, raw in group.items():
            p = frozen["policies"][method]
            assert raw["policy_sha256"].item() == fingerprint(output / "policies.json")
            low, high = (raw[p[key]["arm"]] for key in ("low", "high"))
            assert np.array_equal(raw["mixed"], np.where((coin < p["p_high"])[:, None], high, low))
            assert np.array_equal(raw["assigned_arm"], np.where(coin < p["p_high"], p["high"]["arm"], p["low"]["arm"]))
            assert (output / "policies.json").stat().st_mtime_ns <= (output / f"test_{r}_{method}.npz").stat().st_mtime_ns
            check_traces(output / f"test_{r}_{method}_steps.csv.gz", raw, n)
    results = read(output / "results.json")
    # Normalize NumPy arrays in the bootstrap summaries before comparing with the archived JSON.
    def normalized(value):
        return json.loads(json.dumps(value, default=lambda array: array.tolist()))

    assert results["pooled"] == normalized(summarize(groups))
    assert results["by_regime"] == {r: normalized(summarize([g])) for r, g in zip(REGIMES, groups)}
    dump(output / "verification.json", {"calibration_missions": len(REGIMES)*PROTOCOL["calibration_per_regime"],
                                         "paired_missions": len(REGIMES)*n, "methods": list(METHODS),
                                         "paired_result_recount": True, "per_mission_trace_recount": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--completeness", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.previous, args.completeness, args.out)
