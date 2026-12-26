"""Calibrate rolling-launch policies on task-level risk and test on independent missions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

import climb_model as model
import improve_climb as improved
from expand_climb import predict, save_arrays, load_arrays, selected
from risk_matched_climb import fingerprint, matched_policy, paired
from run_climb import REGIMES, dump, mission


METHODS = ("outcome", "scenario128")
ARMS = ("reject", "transfer", "guard80", "guard95")
PROTOCOL = {
    "fit_seed": 1014101,
    "prefix_buffer_seed": 1621001,
    "buffer_per_regime": 600,
    "calibration_seed": 1631001,
    "calibration_per_regime": 64,
    "test_seed": 1800001,
    "test_per_regime": 128,
    "sensor_offset": 16000,
    "step_coin_offset": 26000,
    "launch_coin_offset": 36000,
    "regime_stride": 79,
    "risk_target": .15,
    "test_equivalence_margin": .05,
    "guard_quantiles": {"guard80": .80, "guard95": .95},
    "methods": list(METHODS),
    "arms": list(ARMS),
    "regimes": list(REGIMES),
    "risk_event": "battery OR corridor OR flight-envelope violation in executed prefixes",
}
FIELDS = ("launched", "complete", "event", "battery_corridor", "flight", "fallback", "no_backup")


def buffers(fit):
    batch = improved.mix(PROTOCOL["prefix_buffer_seed"], PROTOCOL["buffer_per_regime"])
    rng = np.random.default_rng(PROTOCOL["prefix_buffer_seed"] + 7)
    count = len(batch.state)
    batch.state[:, model.X] = rng.uniform(0, 50000, count)
    batch.state[:, model.Z] = rng.uniform(8550, 11880, count)
    batch.state[:, model.SOC] = model.BATTERY_FLOOR_WH + rng.uniform(50, 2500, count)
    batch.state[:, model.VYA] = np.clip(-batch.prior[:, model.WY] + rng.normal(0, 1, count), -9.5, 9.5)
    delay = np.repeat([55 if regime == model.DELAY else 5 for regime in REGIMES],
                      PROTOCOL["buffer_per_regime"])
    local = model.assimilate(batch, rng, delay)
    nominal = model.rollout(local, fit.menu, fit.checks, fit.duration, stop_after=1)
    actual = model.rollout(local, fit.menu, fit.checks, fit.duration, stop_after=1, reference=True)
    error = np.stack((nominal.minimum_power_margin - actual.minimum_power_margin,
                      nominal.minimum_airspeed_margin - actual.minimum_airspeed_margin), axis=-1)
    return {name: np.maximum(np.quantile(error, q, axis=0), 0.0)
            for name, q in PROTOCOL["guard_quantiles"].items()}


def apply_guard(local, fit, policy, prediction, coins, buffer):
    rollout, probabilities = prediction
    prefix = model.rollout(local, fit.menu, fit.checks, fit.duration, stop_after=1)
    safe = ((prefix.minimum_power_margin >= buffer[:, 0]) &
            (prefix.minimum_airspeed_margin >= buffer[:, 1]))

    def rank(settings):
        if settings.get("decline_all"):
            return np.full(len(local.state), -1, dtype=np.int8)
        eligible = safe & rollout.preflight_ok & (probabilities[1] <= settings["limit"])
        return improved.selection(rollout, probabilities, settings, allowed=eligible)[0].astype(np.int8)

    low = rank(policy["low"])
    if policy["p_high"] == 0.:
        return low
    return np.where(coins < policy["p_high"], rank(policy["high"]), low)


def endpoints(batch, method, arm, fit_tuple, policy, region, sensor_seed, step_coins, guard):
    if arm == "reject":
        return np.zeros((len(batch.state), len(FIELDS)), dtype=np.int8)
    fit, estimator, prior = fit_tuple
    step = 0

    def selector(local):
        nonlocal step
        prediction = predict(local, fit, estimator, prior, (method,))[method]
        coins = step_coins[step, local.block_id]
        step += 1
        if arm == "transfer":
            return selected(method, policy, prediction, coins)
        return apply_guard(local, fit, policy, prediction, coins, guard[arm])

    _, _, end = mission(batch, fit, None, None, region, sensor_seed, method, selector=selector)
    return np.column_stack((np.ones(len(batch.state), dtype=bool), end["valid"],
                            end["violation"] | end["physical_violation"], end["violation"],
                            end["physical_violation"], end["fallback_count"] > 0,
                            end["reason"] == "no_backup")).astype(np.int8)


def trial(stage, region_index, out, fit_tuple, policies, guard, frozen=None):
    region = REGIMES[region_index]
    filename = out / f"mission_{stage}_{region}.npz"
    if filename.exists():
        return load_arrays(filename)
    count = PROTOCOL[f"{stage}_per_regime"]
    seed = PROTOCOL[f"{stage}_seed"] + PROTOCOL["regime_stride"] * region_index
    batch = model.make_batch(seed, count, region, mission=True)
    sensor_seed = seed + PROTOCOL["sensor_offset"]
    step_coins = np.random.default_rng(seed + PROTOCOL["step_coin_offset"]).random((43, count))
    task_coin = np.random.default_rng(seed + PROTOCOL["launch_coin_offset"]).random(count)
    records = {}
    start = perf_counter()
    for method in METHODS:
        names = ARMS if frozen is None else {
            "transfer", frozen[method]["low"]["arm"], frozen[method]["high"]["arm"]
        }
        methods = {arm: endpoints(batch, method, arm, fit_tuple, policies[method],
                                  region, sensor_seed, step_coins, guard) for arm in sorted(names)}
        for arm, data in methods.items():
            records[f"{method}_{arm}"] = data
        if frozen is not None:
            menu = frozen[method]
            m = task_coin < menu["p_high"]
            records[f"{method}_mixed"] = np.where(m[:, None], methods[menu["high"]["arm"]],
                                                    methods[menu["low"]["arm"]])
    save_arrays(filename, records)
    print(stage, region, f"{perf_counter()-start:.1f}s", flush=True)
    return records


def freeze(calibration):
    total = PROTOCOL["calibration_per_regime"] * len(REGIMES)
    result = {}
    details = {}
    target = PROTOCOL["risk_target"]
    for method in METHODS:
        counts = np.array([[sum(b[f"{method}_{arm}"][:, i].sum() for b in calibration)
                            for i in (2, 1)] for arm in ARMS])
        opts = [{"arm": arm} for arm in ARMS]
        details[method] = {arm: {"events": int(count[0]), "completed": int(count[1])}
                           for arm, count in zip(ARMS, counts)}
        if counts[:, 0].max() / total < target:
            i = max(range(len(opts)), key=lambda j: (counts[j, 1], -counts[j, 0]))
            risk, yield_rate = counts[i] / total
            result[method] = dict(low=opts[i], high=opts[i], p_high=0., target_reachable=False,
                                  calibration_expected_risk=risk, calibration_expected_valid=yield_rate)
        else:
            result[method] = matched_policy(opts, counts, total, target)
            result[method]["target_reachable"] = True
    return result, details


def compare(groups, comparison, candidate_stage="mixed", baseline_stage=None):
    baseline_stage = baseline_stage or candidate_stage
    a = f"{comparison[0]}_{candidate_stage}"
    b = f"{comparison[1]}_{baseline_stage}"
    split = [{"outcome": t[a][:, :3], "reference": t[b][:, :3]} for t in groups]
    computed = paired(split, "reference")
    lo, hi = computed["risk_ci90"]
    margin = PROTOCOL["test_equivalence_margin"]
    computed["equivalent_risk"] = bool(lo > -margin and hi < margin)
    return computed


def summarize(groups):
    result = {}
    for method in METHODS:
        result[method] = {}
        for stage in ("transfer", "mixed"):
            data = np.concatenate([g[f"{method}_{stage}"] for g in groups])
            row = {"n": len(data), **{f: int(n) for f, n in zip(FIELDS, data.sum(axis=0))}}
            row["event_given_launch"] = row["event"] / row["launched"] if row["launched"] else None
            row["complete_given_launch"] = row["complete"] / row["launched"] if row["launched"] else None
            result[method][stage] = row
    return {"methods":result, "mixed_outcome_vs_scenario128":compare(groups, METHODS),
            "outcome_mixed_vs_transfer":compare(groups, ("outcome","outcome"), baseline_stage="transfer"),
            "scenario_mixed_vs_transfer":compare(groups, ("scenario128","scenario128"), baseline_stage="transfer")}


def run(previous, out, workers):
    policy_file = previous / "policies.json"
    key = str(PROTOCOL["fit_seed"])
    policies = json.loads(policy_file.read_text(encoding="utf-8"))[key]
    checkpoint = previous / f"fit_{key}.joblib"
    _, fit, estimator, prior = joblib.load(checkpoint)
    recorded = {**PROTOCOL, "policy_sha256": fingerprint(policy_file),
                "checkpoint_sha256": fingerprint(checkpoint),
                "code_sha256": {name: fingerprint(Path(__file__).with_name(name))
                                 for name in ("task_risk_climb.py", "expand_climb.py", "run_climb.py",
                                              "climb_model.py", "improve_climb.py", "risk_matched_climb.py")}}
    configuration = out / "mission_calibration_protocol.json"
    if configuration.exists() and json.loads(configuration.read_text(encoding="utf-8")) != recorded:
        raise ValueError("Incompatible mission protocol")
    dump(configuration, recorded)
    guard = buffers(fit)
    dump(out / "launch_buffer.json", guard)
    inputs = (fit, estimator, prior), policies, guard
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(trial, "calibration", i, out, *inputs) for i in range(len(REGIMES))]
        calibration = [j.result() for j in jobs]
        frozen, counts = freeze(calibration)
        dump(out / "launch_policies.json", {"rules":frozen,"calibration_counts":counts})
        print("Mission-level policies frozen.", flush=True)
        jobs = [pool.submit(trial, "test", i, out, *inputs, frozen) for i in range(len(REGIMES))]
        tests = [j.result() for j in jobs]
    dump(out / "mission_calibrated.json", {
        "pooled": summarize(tests),
        "by_regime": {name: summarize([g]) for name,g in zip(REGIMES,tests)},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args.previous, args.out, args.workers)
