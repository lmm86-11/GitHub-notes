"""Measure closed-loop transfer of the independently calibrated short-window policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

import climb_model as model
from expand_climb import predict, selected
from risk_matched_climb import fingerprint, paired
from run_climb import REGIMES, dump, mission


METHODS = ("outcome", "scenario128")
MISSIONS_PER_REGIME = 48
MISSION_SEED = 1113101
OBSERVATION_SEED = 1133101
COIN_SEED = 1153101
REFIT_STRIDE = 1000
REGIME_STRIDE = 79


def run_regime(fit_index, index, fit_seed, fit_file, policies):
    _, fit, estimator, prior = joblib.load(fit_file)
    offset = fit_index * REFIT_STRIDE + index * REGIME_STRIDE
    regime = REGIMES[index]
    batch = model.make_batch(MISSION_SEED + offset, MISSIONS_PER_REGIME, regime, mission=True)
    coins = np.random.default_rng(COIN_SEED + offset).random((43, MISSIONS_PER_REGIME))
    records = {}
    start = perf_counter()
    for method in METHODS:
        step = 0

        def selector(local):
            nonlocal step
            probability = predict(local, fit, estimator, prior, (method,))[method]
            choices = selected(method, policies[method], probability, coins[step, local.block_id])
            step += 1
            return choices

        _, path, endpoint = mission(batch, fit, None, None, regime, OBSERVATION_SEED + offset,
                                    method, selector=selector)
        for row in path:
            row["fit_seed"] = fit_seed
        records[method] = endpoint, path
    print(f"missions {fit_seed} {regime}: {perf_counter() - start:.1f}s", flush=True)
    return fit_seed, regime, records


def summarize(strata):
    metrics = {}
    paired_input = []
    for _, _, records in strata:
        mapped = {}
        for method in METHODS:
            end = records[method][0]
            mapped[method] = np.column_stack((np.zeros(len(end["valid"]), dtype=np.int8),
                                              end["valid"], end["violation"]))
        paired_input.append(mapped)
    for method in METHODS:
        endpoints = [records[method][0] for _, _, records in strata]
        reasons = np.concatenate([e["reason"] for e in endpoints])
        counter = {
            key: int(np.count_nonzero(np.concatenate([e[key] for e in endpoints])))
            for key in ("valid", "violation", "physical_violation", "fallback_count")
        }
        metrics[method] = dict(n=len(reasons), completed=counter["valid"],
                               battery_or_corridor=counter["violation"],
                               flight_envelope=counter["physical_violation"],
                               used_fallback=counter["fallback_count"],
                               terminal_status={str(state): int((reasons == state).sum())
                                                for state in np.unique(reasons)})
    return {"methods": metrics, "paired_outcome_vs_scenario128": paired(paired_input, "scenario128")}


def write_rows(path, rows):
    with gzip.open(path, "wt", encoding="ascii", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(short_window, out, workers):
    short_protocol = json.loads((short_window / "protocol.json").read_text(encoding="utf-8"))
    policies_path = short_window / "policies.json"
    policies = json.loads(policies_path.read_text(encoding="utf-8"))
    seeds = short_protocol["fit_seeds"]
    fit_files = {seed: short_window / f"fit_{seed}.joblib" for seed in seeds}
    specification = {
        "short_window_policies_sha256": fingerprint(policies_path),
        "short_window_protocol_sha256": fingerprint(short_window / "protocol.json"),
        "fit_sha256": {str(seed): fingerprint(p) for seed, p in fit_files.items()},
        "script_sha256": fingerprint(Path(__file__)),
        "mission_seed": MISSION_SEED, "observation_seed": OBSERVATION_SEED,
        "coin_seed": COIN_SEED, "refit_stride": REFIT_STRIDE, "regime_stride": REGIME_STRIDE,
        "missions_per_regime": MISSIONS_PER_REGIME, "methods": METHODS, "regimes": list(REGIMES),
        "risk_matching": "2% short-window policies transferred without mission-level recalibration",
    }
    dump(out / "mission_protocol.json", specification)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        queue = [pool.submit(run_regime, j, i, seed, fit_files[seed], policies[str(seed)])
                 for j, seed in enumerate(seeds) for i in range(len(REGIMES))]
        strata = [job.result() for job in queue]
    endpoints = []
    paths = []
    for seed, regime, records in strata:
        for planner, (end, path) in records.items():
            for i, values in enumerate(zip(*end.values())):
                endpoints.append(dict(fit_seed=seed, regime=regime, planner=planner,
                                      block=i, **dict(zip(end, values))))
            paths.extend(path)
    write_rows(out / "mission_endpoints.csv.gz", endpoints)
    write_rows(out / "mission_paths.csv.gz", paths)
    dump(out / "missions.json", {
        "by_refit": {seed: summarize([s for s in strata if s[0] == seed]) for seed in seeds},
        "pooled": summarize(strata),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-window", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.short_window, args.out, args.workers)
