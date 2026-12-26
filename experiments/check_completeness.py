"""Recount the short, mission, and external results from stored row-level outcomes."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from conditional_climb import DESIGN, METHODS
from expand_climb import load_arrays
from replay_heldout_winds import validated_profiles
from risk_matched_climb import fingerprint
from run_climb import REGIMES, dump
from task_risk_climb import FIELDS, PROTOCOL


ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "experiments/results/completeness-20261201"
TASK = R / "mission-disjoint"
P = ROOT / "experiments/results/expanded-20261201"
SOURCE = ROOT / "experiments/data/holdout-native-20261201/matched_profiles.csv"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def protocol_checks():
    for name in ("short_protocol.json", "mission_calibration_protocol.json"):
        protocol = read((R if name.startswith("short") else TASK) / name)
        for source_name, checksum in protocol["code_sha256"].items():
            assert fingerprint(ROOT / "experiments" / source_name) == checksum, source_name
        if name.startswith("short"):
            for seed, checksum in protocol["checkpoint_sha256"].items():
                assert fingerprint(P / f"fit_{seed}.joblib") == checksum
        else:
            assert fingerprint(P / f"fit_{protocol['fit_seed']}.joblib") == protocol["checkpoint_sha256"]
            assert fingerprint(P / "policies.json") == protocol["policy_sha256"]


def short_checks():
    rows = read(R / "short_test.json")["pooled"]
    policies = read(R / "short_policies.json")
    all_rows = {m: [] for m in METHODS}
    for fit in DESIGN["refits"]:
        calibrations = [load_arrays(R / f"calibration_{fit}_{r}.npz") for r in REGIMES]
        tests = [load_arrays(R / f"test_{fit}_{r}.npz") for r in REGIMES]
        for method in METHODS:
            p = policies[str(fit)][method]
            weighted = np.dot([1-p["p_high"], p["p_high"]], p["endpoint_risks"])
            assert np.isclose(weighted, DESIGN["risk_target"])
            assert sum(len(b[method]) == len(calibrations[0][method]) for b in calibrations) == 4
            for b in tests:
                values = b[method]
                assert values.shape == (DESIGN["test_per_regime"], 8)
                assert np.array_equal(values[:, 2] != 0, np.any(values[:, 3:5], axis=1))
                all_rows[method].append(values)
    expected = len(REGIMES) * len(DESIGN["refits"]) * DESIGN["test_per_regime"]
    for method, shards in all_rows.items():
        data = np.concatenate(shards)
        assert len(data) == expected == rows["methods"][method]["n"]
        count = rows["methods"][method]
        assert int((data[:, 0] >= 0).sum()) == count["dispatch_count"]
        assert data[:, 1:3].sum(axis=0).tolist() == [count["valid_count"], count["violation_count"]]
        if method != "outcome":
            diff = np.concatenate(all_rows["outcome"])[:, 1:3] - data[:, 1:3]
            pair = rows["paired_outcome_vs"][method]
            assert np.allclose(diff.mean(axis=0), [pair["valid_delta"], pair["risk_delta"]])
            assert (min(pair["risk_ci90"]) > -.005 and max(pair["risk_ci90"]) < .005) == pair["equivalent_risk"]
    direct = np.concatenate(all_rows["conditional"])[:, 1:3] - np.concatenate(all_rows["resampled"])[:, 1:3]
    contrast = read(R / "conditioned_vs_uniform.json")
    assert np.allclose(direct.mean(axis=0), [contrast["valid_delta"], contrast["risk_delta"]])
    return expected


def mission_checks():
    protocol = read(TASK / "launch_policies.json")
    assert fingerprint(R / "launch_policies.json") == fingerprint(TASK / "launch_policies.json")
    assert fingerprint(R / "launch_buffer.json") == fingerprint(TASK / "launch_buffer.json")
    report = read(TASK / "mission_calibrated.json")["pooled"]
    starts = read(TASK / "mission_initiation.json")
    streams = [PROTOCOL["prefix_buffer_seed"] + offset for offset in (0, 7)]
    for stage in ("calibration", "test"):
        offsets = [0, PROTOCOL["sensor_offset"], PROTOCOL["step_coin_offset"]]
        if stage == "test":
            offsets.append(PROTOCOL["launch_coin_offset"])
        streams.extend(PROTOCOL[f"{stage}_seed"] + i * PROTOCOL["regime_stride"] + offset
                       for i in range(len(REGIMES)) for offset in offsets)
    assert len(set(streams)) == len(streams)
    for method in PROTOCOL["methods"]:
        policy = protocol["rules"][method]
        for arm in PROTOCOL["arms"]:
            arrays = [load_arrays(TASK / f"mission_calibration_{r}.npz")[f"{method}_{arm}"] for r in REGIMES]
            calibration = np.concatenate(arrays)
            assert len(calibration) == 256
            counts = protocol["calibration_counts"][method][arm]
            assert calibration[:, [1, 2]].sum(axis=0).tolist() == [counts["completed"], counts["events"]]
        weighted = np.dot([1-policy["p_high"], policy["p_high"]], policy["endpoint_risks"])
        assert np.isclose(weighted, PROTOCOL["risk_target"])
        combined = {mode: [] for mode in ("transfer", "mixed")}
        initiated = {mode: 0 for mode in combined}
        for idx, regime in enumerate(REGIMES):
            calibration_file = f"mission_calibration_{regime}.npz"
            earlier_calibration = R / calibration_file
            if earlier_calibration.exists():
                assert fingerprint(TASK / calibration_file) == fingerprint(earlier_calibration)
            row = load_arrays(TASK / f"mission_test_{regime}.npz")
            first = load_arrays(TASK / f"mission_first_step_{regime}.npz")
            launch_seed = PROTOCOL["test_seed"] + idx * PROTOCOL["regime_stride"] + PROTOCOL["launch_coin_offset"]
            choose_high = np.random.default_rng(launch_seed).random(PROTOCOL["test_per_regime"]) < policy["p_high"]
            mixed = np.where(choose_high[:, None], row[f"{method}_{policy['high']['arm']}"],
                             row[f"{method}_{policy['low']['arm']}"])
            for mode in combined:
                data = row[f"{method}_{mode}"]
                assert np.array_equal(data[:, 2] != 0, np.any(data[:, 3:5], axis=1))
                assert not np.any(data[data[:, 0] == 0, 1:])
                step = first[f"{method}_{mode}"]
                assert not np.any(data[~step, 1:6])
                assert not np.any(step & (data[:, 0] == 0))
                initiated[mode] += int(step.sum())
                combined[mode].append(data)
            assert np.array_equal(mixed, row[f"{method}_mixed"])
        for mode, arrays in combined.items():
            data = np.concatenate(arrays)
            assert len(data) == report["methods"][method][mode]["n"] == 512
            assert data.sum(axis=0).tolist() == [report["methods"][method][mode][f] for f in FIELDS]
            assert initiated[mode] == starts[method][mode]["initiated"]
            assert np.isclose(data[:, 2].sum() / initiated[mode], starts[method][mode]["event_per_initiated"])
    pair = report["mixed_outcome_vs_scenario128"]
    assert (min(pair["risk_ci90"]) > -.05 and max(pair["risk_ci90"]) < .05) == pair["equivalent_risk"]
    return 512


def replay_checks(source=SOURCE):
    report = read(R / "external_replay.json")
    assert fingerprint(source) == report["matched_profiles_sha256"]
    assert fingerprint(R / "short_policies.json") == report["policy_sha256"]
    profiles = validated_profiles(source)
    manifest = read(source.with_name("weather_sources.json"))
    assert manifest["available_profiles"] == len(profiles)
    assert manifest["scheduled_profiles"] == len(profiles) + len(manifest["exclusions"])
    assert not any((x["date"], x["site"], x["lead_h"]) in profiles for x in manifest["exclusions"])
    with (R / "external_decisions.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    seen = Counter((r["date"], r["site"], int(r["lead_h"]), r["method"]) for r in records)
    assert seen == Counter((*key, method) for key in profiles for method in METHODS)
    for lead, details in report["lead_summary"].items():
        for method in METHODS:
            selected = [r for r in records if r["lead_h"] == lead and r["method"] == method]
            expected = details["groups"]["all"][method]
            assert len(selected) == expected["n"]
            assert sum(int(r["choice"]) >= 0 for r in selected) == expected["dispatched"]
            for metric in ("event", "effective"):
                assert sum(int(r[metric]) for r in selected) == expected[metric]
    assert report["shared_station_dates"] == sum((day, site, 12) in profiles for day, site, lead in profiles if lead == 6)
    return len(profiles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, default=SOURCE, help="Matched profiles CSV used for replay")
    args = parser.parse_args()
    protocol_checks()
    outcome = {"short_windows": short_checks(), "mission_windows": mission_checks(),
               "matched_replays": replay_checks(args.profiles)}
    dump(R / "verification_complete.json", outcome)
    print(outcome)
