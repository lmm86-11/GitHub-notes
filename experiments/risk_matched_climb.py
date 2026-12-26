"""Calibrate short-window planners at equal reference risk and verify on fresh blocks."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
from scipy.stats import beta

import climb_model as model
import climb_planners as planners
import improve_climb as improved
from run_climb import REGIMES, dump


METHODS = ("outcome", "scenario_rank", "marginal_tuned", "joint", "scenario")
DESIGN = {
    "calibration_seed": 928109,
    "test_seeds": [941119, 963173],
    "regime_seed_stride": 79,
    "calibration_per_regime": 8192,
    "test_per_regime": 8192,
    "policy_coin_seeds": [333017, 333101],
    "risk_levels": [0.02, 0.01],
    "equivalence_margin": 0.005,
    "maximum_paired_risk_rise": 0.01,
    "target_valid_gain": 0.05,
    "bootstrap_seed": 477173,
    "bootstrap_draws": 19999,
    "regimes": list(REGIMES),
    "methods": list(METHODS),
}
CHUNK = 512
TEST_COLUMNS = ("split", "regime", "block", "risk_target", "method", "high", "choice",
                "valid", "violation", "battery_violation", "corridor_violation",
                "physical_violation", "task_failure", "oracle_feasible")


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def policy_grid(method, members):
    if method in ("outcome", "scenario_rank"):
        limits = np.arange(members + 1) / members
        if method == "outcome":
            limits = np.unique(np.concatenate((
                np.geomspace(0.00025, 1.0, 65), improved.LIMITS,
            )))
        grid = [
            {"limit": float(limit), "penalty": penalty}
            for limit in limits for penalty in improved.PENALTIES
        ]
    elif method == "scenario":
        grid = [
            planners.initial_config(method, value=float(limit / members))
            for limit in range(members + 1)
        ]
    else:
        coverage = (0.0, 0.10, 0.20, 0.30) + planners.DEVELOPMENT_COVERAGE
        grid = planners.search_configurations(method, coverage)
    return [{"decline_all": True}] + grid


def predict(batch, fit, classifier):
    pred = planners.predictions(batch, fit, ("scenario", "scenario_rank"))
    probabilities = {
        "outcome": improved.probabilities(classifier, batch, pred.nominal, fit.menu),
        "scenario_rank": (pred.scenario_useful, pred.scenario_segment_risk),
    }
    return pred, probabilities


def decide(method, config, fit, cal, pred, probabilities):
    if config.get("decline_all"):
        return np.full(len(pred.nominal.preflight_ok), -1, dtype=np.int8)
    if method in probabilities:
        index, _, _ = improved.selection(pred.nominal, probabilities[method], config)
    else:
        index, _, _ = planners.choose(fit, cal, pred, config)
    return index.astype(np.int8)


def chunks(seed, number, regime_index):
    regime = REGIMES[regime_index]
    batch = model.make_batch(seed + DESIGN["regime_seed_stride"] * regime_index,
                             number, regime)
    for start in range(0, number, CHUNK):
        yield batch.take(slice(start, start + CHUNK))


def matched_policy(options, counts, total, target):
    """Maximize calibration utility on the convex hull at the target risk."""
    risk = counts[:, 0] / total
    utility = counts[:, 1] / total
    low = np.flatnonzero(risk <= target)
    high = np.flatnonzero(risk >= target)
    if not len(high):
        raise RuntimeError(f"Grid does not reach target {target:.2%}; max is {max(risk):.2%}")
    best = None
    for i in low:
        for j in high:
            width = risk[j] - risk[i]
            choose_high = (target - risk[i]) / width if width else 0.0
            valid = utility[i] + choose_high * (utility[j] - utility[i])
            # Prefer deterministic policies and closer endpoints at equal utility.
            key = (round(valid, 12), choose_high in (0.0, 1.0), -width)
            if best is None or key > best[0]:
                best = (key, i, j, choose_high)
    _, i, j, choose_high = best
    if choose_high in (0.0, 1.0):
        i = j if choose_high == 1.0 else i
        j, choose_high = i, 0.0
    return {
        "low": options[i], "high": options[j], "p_high": choose_high,
        "endpoint_risks": [risk[i], risk[j]],
        "calibration_expected_risk": (1 - choose_high) * risk[i] + choose_high * risk[j],
        "calibration_expected_valid": (1 - choose_high) * utility[i] + choose_high * utility[j],
    }


def calibration_regime(i, grids, fit, cal, classifier):
    n = DESIGN["calibration_per_regime"]
    counts = {m: np.zeros((len(grid), 2), dtype=np.int64) for m, grid in grids.items()}
    t0 = perf_counter()
    for batch in chunks(DESIGN["calibration_seed"], n, i):
        pred, probabilities = predict(batch, fit, classifier)
        truth = model.rollout(batch, fit.menu, fit.checks, fit.duration, reference=True)
        labels = improved.labels(truth)
        rows = np.arange(len(labels))
        for m, grid in grids.items():
            for k, config in enumerate(grid):
                choice = decide(m, config, fit, cal, pred, probabilities)
                picked = labels[rows, np.maximum(choice, 0)]
                active = choice >= 0
                counts[m][k] += ((active & (picked == 2)).sum(),
                                 (active & (picked == 1)).sum())
    print(f"calibration {REGIMES[i]} complete in {perf_counter() - t0:.1f}s", flush=True)
    return counts


def calibrate(out, protocol, fit, cal, classifier, workers):
    n = DESIGN["calibration_per_regime"]
    grids = {m: policy_grid(m, len(fit.scenario_idx)) for m in METHODS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(calibration_regime, i, grids, fit, cal, classifier)
                for i in range(len(REGIMES))]
        strata = [job.result() for job in jobs]
    counts = {m: np.sum([s[m] for s in strata], axis=0) for m in METHODS}
    total = n * len(REGIMES)
    all_points = {
        method: [{"config": config, "violation_count": int(adverse), "valid_count": int(valid)}
                 for config, (adverse, valid) in zip(grid, counts[method])]
        for method, grid in grids.items()
    }
    dump(out / "calibration_grid.json", {"count": total, "methods": all_points})
    points = {
        str(target): {
            m: matched_policy(grids[m], counts[m], total, target) for m in METHODS
        } for target in DESIGN["risk_levels"]
    }
    strongest = {
        k: max(METHODS[1:], key=lambda m: settings[m]["calibration_expected_valid"])
        for k, settings in points.items()
    }
    dump(out / "frozen.json", {
        "protocol": protocol, "points": points, "strongest_calibration_baseline": strongest,
    })
    print("Calibration frozen; test outcomes have not been generated.", flush=True)


def metrics(groups, method):
    values = np.concatenate([group[method] for group in groups])
    total = len(values)
    dispatch = int((values[:, 0] >= 0).sum())
    keys = ("valid", "violation", "battery_violation", "corridor_violation",
            "physical_violation", "task_failure", "oracle_feasible")
    result = {"n": total, "dispatch_count": dispatch, "dispatch_rate": dispatch / total}
    for j, key in enumerate(keys, 1):
        result[f"{key}_count"] = int(values[:, j].sum())
        result[f"{key}_rate"] = result[f"{key}_count"] / total
    result["violation_given_dispatch"] = result["violation_count"] / dispatch if dispatch else None
    return result


def paired(groups, baseline):
    """Resample paired block differences within each split-by-regime stratum."""
    rng = np.random.default_rng(DESIGN["bootstrap_seed"])
    draws = DESIGN["bootstrap_draws"]
    signs = np.array([-1, 0, 1])
    total = sum(len(g["outcome"]) for g in groups)
    result = {}
    for column, name, confidence in ((1, "valid", .95), (2, "risk", .90)):
        boot = np.zeros(draws, dtype=np.int64)
        counts = np.zeros(3, dtype=np.int64)
        for group in groups:
            diff = group["outcome"][:, column] - group[baseline][:, column]
            frequencies = np.bincount(diff + 1, minlength=3)
            counts += frequencies
            boot += rng.multinomial(len(diff), frequencies / len(diff), draws) @ signs
        tail = (1 - confidence) / 2
        result[f"{name}_delta"] = (counts[2] - counts[0]) / total
        result[f"{name}_ci{round(confidence * 100)}"] = np.quantile(
            boot / total, [tail, 1 - tail]
        )
        if name == "risk":
            only_base, _, only_new = (int(k) for k in counts)
            upper = 1.0 if only_new == total else beta.ppf(.975, only_new + 1, total - only_new)
            lower = 0.0 if only_base == 0 else beta.ppf(.025, only_base, total - only_base + 1)
            result["risk_only_outcome"] = only_new
            result["risk_only_baseline"] = only_base
            result["risk_delta_upper95"] = float(upper - lower)
            lo, hi = result["risk_ci90"]
            result["equivalent_risk"] = lo > -DESIGN["equivalence_margin"] and hi < DESIGN["equivalence_margin"]
    return result


def summary(groups):
    return {
        "methods": {m: metrics(groups, m) for m in METHODS},
        "paired_outcome_vs": {m: paired(groups, m) for m in METHODS[1:]},
    }


def test_regime(split, i, seed, coins, points, fit, cal, classifier, shard):
    n = DESIGN["test_per_regime"]
    regime = REGIMES[i]
    t0 = perf_counter()
    by_point = {k: {m: [] for m in METHODS} for k in points}
    with shard.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        for batch in chunks(seed, n, i):
            pred, probabilities = predict(batch, fit, classifier)
            ref = model.rollout(batch, fit.menu, fit.checks, fit.duration, reference=True)
            truth = improved.labels(ref)
            rows = np.arange(len(truth))
            oracle_feasible = (truth == 1).any(axis=1)
            for key, policies in points.items():
                for m, policy in policies.items():
                    high = coins[batch.block_id] < policy["p_high"]
                    low_choice = decide(m, policy["low"], fit, cal, pred, probabilities)
                    high_choice = low_choice
                    if policy["p_high"] > 0.0:
                        high_choice = decide(m, policy["high"], fit, cal, pred, probabilities)
                    choice = np.where(high, high_choice, low_choice)
                    idx = (rows, np.maximum(choice, 0))
                    dispatched = choice >= 0
                    selected = truth[idx]
                    data = np.column_stack((
                        choice,
                        dispatched & (selected == 1),
                        dispatched & (selected == 2),
                        dispatched & (ref.segment_min[idx + (0,)] < 0),
                        dispatched & (ref.segment_min[idx + (1,)] < 0),
                        dispatched & ~ref.flight_ok[idx],
                        dispatched & ~ref.task_ok[idx],
                        oracle_feasible,
                    )).astype(np.int8)
                    by_point[key][m].append(data)
                    writer.writerows(
                        (split, regime, block, key, m, coin, *record)
                        for block, coin, record in zip(batch.block_id.tolist(),
                                                       high.astype(int).tolist(), data.tolist())
                    )
    print(f"test {split} {regime} complete in {perf_counter() - t0:.1f}s", flush=True)
    return {
        key: {m: np.concatenate(blocks) for m, blocks in data.items()}
        for key, data in by_point.items()
    }


def test(out, protocol, frozen, fit, cal, classifier, workers):
    if protocol != frozen["protocol"]:
        raise RuntimeError("Test inputs do not match the frozen protocol and model checksum")
    n = DESIGN["test_per_regime"]
    points = frozen["points"]
    groups_by_split = {}
    evaluated = out / "test_windows.csv"
    temporary = evaluated.with_suffix(".tmp")
    with TemporaryDirectory(dir=out) as scratch, ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = []
        for split, (seed, coin_seed) in enumerate(zip(DESIGN["test_seeds"], DESIGN["policy_coin_seeds"]), 1):
            groups_by_split[str(split)] = {}
            coins = np.random.default_rng(coin_seed).random((len(REGIMES), n))
            for i, regime in enumerate(REGIMES):
                shard = Path(scratch) / f"{split}_{regime}.csv"
                future = pool.submit(test_regime, split, i, seed, coins[i], points,
                                     fit, cal, classifier, shard)
                jobs.append((str(split), regime, shard, future))
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerow(TEST_COLUMNS)
            for split, regime, shard, future in jobs:
                groups_by_split[split][regime] = future.result()
                with shard.open("r", encoding="utf-8", newline="") as records:
                    for line in records:
                        stream.write(line)
    temporary.replace(evaluated)
    report = {}
    for key in points:
        by_split = {
            split: {
                "regimes": {r: summary([data[key]]) for r, data in groups.items()},
                "balanced": summary([data[key] for data in groups.values()]),
            }
            for split, groups in groups_by_split.items()
        }
        combined = summary([data[key] for groups in groups_by_split.values() for data in groups.values()])
        primary_baseline = frozen["strongest_calibration_baseline"][key]
        report[key] = {"by_split": by_split, "combined": combined, "primary_baseline": primary_baseline}

    result = report[str(DESIGN["risk_levels"][0])]
    comparison = result["combined"]["paired_outcome_vs"][result["primary_baseline"]]
    gate = {
        "risk_equivalent": bool(comparison["equivalent_risk"]),
        "valid_gain_at_least_target": bool(comparison["valid_delta"] >= DESIGN["target_valid_gain"]),
        "valid_ci_excludes_zero": bool(comparison["valid_ci95"][0] > 0.0),
        "risk_noninferior": bool(comparison["risk_delta_upper95"] <= DESIGN["maximum_paired_risk_rise"]),
    }
    dump(out / "test_summary.json", {"points": report, "primary_gate": gate, "passed": all(gate.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("calibrate", "test"), required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = {
        **DESIGN,
        "model_sha256": fingerprint(args.fit),
        "code_sha256": {
            name: fingerprint(Path(__file__).with_name(name))
            for name in ("risk_matched_climb.py", "climb_model.py", "climb_planners.py", "improve_climb.py")
        },
        "bootstrap_unit": "paired window, stratified by seed group and regime",
    }
    path = args.out / "protocol.json"
    frozen_path = args.out / "frozen.json"
    fit, cal, classifier, _ = joblib.load(args.fit)
    if fit.duration != 360 or fit.checks != 3 or len(fit.menu) != 9 or len(fit.scenario_idx) != 32:
        raise ValueError("Expected the established 360-second, 9-candidate, 32-scenario simulator")
    if args.stage == "calibrate":
        if frozen_path.exists():
            raise FileExistsError(frozen_path)
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Protocol differs from the recorded calibration protocol")
        dump(path, protocol)
        calibrate(args.out, protocol, fit, cal, classifier, args.workers)
    else:
        if (args.out / "test_summary.json").exists():
            raise FileExistsError(args.out / "test_summary.json")
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        test(args.out, protocol, frozen, fit, cal, classifier, args.workers)


if __name__ == "__main__":
    main()
