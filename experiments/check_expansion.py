"""Recompute expanded-study denominators and counts from archived decision records."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from expand_climb import METHODS, grid, load_arrays, make_split
from risk_matched_climb import fingerprint, paired
from run_climb import dump


NAME_ORDER = ("valid", "violation", "battery_violation", "corridor_violation",
              "physical_violation", "task_failure", "oracle_feasible")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_selection(data, n, candidates):
    assert data.shape == (n, 8)
    assert np.all((data[:, 0] >= -1) & (data[:, 0] < candidates))
    selected = data[:, 0] >= 0
    assert np.all((data[:, 1:] == 1) | (data[:, 1:] == 0))
    assert np.array_equal((data[:, 3:5] != 0).any(axis=1), data[:, 2] != 0)
    assert (data[~selected, 1:7] == 0).all()
    assert (data[:, 1] <= data[:, 7]).all()
    assert not (data[:, 1].astype(bool) & data[:, 2:7].any(axis=1)).any()


def check_summary(groups, summary):
    methods = summary["methods"]
    for method, row in methods.items():
        raw = np.concatenate([b[method] for b in groups])
        assert row["n"] == len(raw)
        assert row["dispatch_count"] == (raw[:, 0] >= 0).sum()
        for j, key in enumerate(NAME_ORDER, start=1):
            assert row[f"{key}_count"] == int(raw[:, j].sum())
            assert np.isclose(row[f"{key}_rate"], raw[:, j].mean())
    for method, row in summary["paired_outcome_vs"].items():
        base = np.concatenate([b[method] for b in groups])
        new = np.concatenate([b["outcome"] for b in groups])
        assert np.isclose(row["valid_delta"], (new[:, 1] - base[:, 1]).mean())
        assert np.isclose(row["risk_delta"], (new[:, 2] - base[:, 2]).mean())
        assert row["risk_only_outcome"] == ((new[:, 2] == 1) & (base[:, 2] == 0)).sum()
        assert row["risk_only_baseline"] == ((new[:, 2] == 0) & (base[:, 2] == 1)).sum()


def expanded_windows(out, protocol):
    n = protocol["test_per_regime"]
    seeds = protocol["fit_seeds"]
    regimes = protocol["regimes"]
    held = load(out / "heldout.json")
    freeze = load(out / "policies.json")
    pooled = []
    for seed in seeds:
        blocks = []
        calibration = []
        for regime in regimes:
            raw = load_arrays(out / f"test_{seed}_{regime}.npz")
            for data in raw.values():
                check_selection(data, n, protocol["candidates"])
            assert set(raw) == set(METHODS) | {"same_screen_cost"}
            assert np.array_equal(raw["outcome"][:, 0] >= 0, raw["same_screen_cost"][:, 0] >= 0)
            blocks.append(raw)
            calibration.append(load_arrays(out / f"calibration_{seed}_{regime}.npz"))
        check_summary(blocks, held["by_refit"][str(seed)])
        pooled.extend(blocks)
        for m in METHODS:
            p = freeze[str(seed)][m]
            options = grid(m)
            stripes = [sum(c[m][options.index(p[edge]), 0] for c in calibration)
                       for edge in ("low", "high")]
            risks = np.array(stripes) / (protocol["calibration_per_regime"] * len(regimes))
            assert np.allclose(risks, p["endpoint_risks"])
            expected = (1 - p["p_high"]) * risks[0] + p["p_high"] * risks[1]
            assert np.isclose(expected, p["calibration_expected_risk"])
            if p["target_reachable"]:
                assert np.isclose(expected, protocol["calibration_target"])
    check_summary(pooled, held["pooled"])
    selected = []
    switched = 0
    for block in pooled:
        moved = block["outcome"][:, 0] != block["same_screen_cost"][:, 0]
        switched += int(moved.sum())
        if moved.any():
            selected.append({m: block[m][moved] for m in ("outcome", "same_screen_cost")})
    return {
        "unique_test_windows": sum(len(g["outcome"]) for g in pooled),
        "decision_records": sum(len(v) for group in pooled for v in group.values()),
        "same_screen_candidate_disagreements": switched,
        "paired_among_changed_choices": paired(selected, "same_screen_cost") if selected else None,
    }


def stress(out, protocol):
    n = protocol["stress_per_regime"]
    seed = protocol["fit_seeds"][0]
    data = load(out / "stress.json")
    methods = ("outcome", "scenario32", "scenario128")
    scopes = {str(sd): [] for sd in protocol["phase_sd_rad"]}
    phase_excursions = {name: 0 for name in scopes}
    for index, regime in enumerate(protocol["regimes"]):
        stored = load_arrays(out / f"stress_{seed}_{regime}.npz")
        reference = load_arrays(out / f"test_{seed}_{regime}.npz")
        batch = make_split(seed + protocol["test_offset"], protocol["test_per_regime"], index)
        noise = np.random.default_rng(seed + protocol["stress_offset"] + index).standard_normal(n)
        for name in scopes:
            shifted = batch.forecast[:n, 11] + float(name) * noise
            phase_excursions[name] += int(np.count_nonzero(np.abs(shifted) > np.pi))
            group = {m: stored[f"{name}_{m}"] for m in methods}
            for m, raw in group.items():
                check_selection(raw, n, protocol["candidates"])
                if name == "0.0":
                    assert np.array_equal(raw, reference[m][:n])
            scopes[name].append(group)
    for name in scopes:
        check_summary(scopes[name], data[name])
    shifts = {}
    for name in scopes:
        if name == "0.0":
            continue
        pairs = {
            m: paired([{"outcome": a[m], "clean": b[m]}
                       for a, b in zip(scopes[name], scopes["0.0"])], "clean")
            for m in methods
        }
        shifts[name] = pairs
    return {"unique_windows": n * len(protocol["regimes"]), "changed_minus_clean": shifts,
            "outside_original_phase_interval": phase_excursions}


def missions(out):
    record = load(out / "missions.json")
    definition = load(out / "mission_protocol.json")
    methods = definition["methods"]
    counts = {}
    key_states = {}
    with gzip.open(out / "mission_endpoints.csv.gz", "rt", encoding="ascii", newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["planner"]
            key = int(row["fit_seed"]), row["regime"], int(row["block"])
            seen = key_states.setdefault(key, set())
            assert method not in seen
            seen.add(method)
            scope = counts.setdefault(method, {"n": 0, "completed": 0, "battery_or_corridor": 0,
                                               "flight_envelope": 0, "used_fallback": 0})
            scope["n"] += 1
            scope["completed"] += row["valid"] == "True"
            scope["battery_or_corridor"] += row["violation"] == "True"
            scope["flight_envelope"] += row["physical_violation"] == "True"
            scope["used_fallback"] += int(row["fallback_count"]) > 0
            assert 0 <= float(row["elapsed_s"]) <= 5100.0001
    assert all(s == set(methods) for s in key_states.values())
    for method, data in counts.items():
        assert all(record["pooled"]["methods"][method][k] == v for k, v in data.items())
    return len(key_states)


def check(out):
    protocol = load(out / "protocol.json")
    for name, sha in protocol["source_sha256"].items():
        assert fingerprint(Path(__file__).with_name(name)) == sha
    windows = expanded_windows(out, protocol)
    phase = stress(out, protocol)
    timing = load(out / "timing.json")
    for row in timing.values():
        raw = np.array(row["samples_ms"])
        assert row["n"] == len(raw) == protocol["timing_calls"]
        assert np.isclose(np.median(raw), row["median_ms"])
        assert np.isclose(np.quantile(raw, .95), row["p95_ms"])
    mission_count = missions(out)
    dump(out / "verification.json", dict(status="pass", short_windows=windows,
                                        phase_stress=phase, new_paired_missions=mission_count,
                                        timing_methods=len(timing)))
    print(windows["decision_records"], "held-out decisions and", mission_count, "paired missions verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)
