"""Compare frozen short-window policies on the shared rolling-mission cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import climb_model as model
from conditional_climb import M, TrainingContext, predict
from expand_climb import load_arrays, save_arrays, selected
from expand_missions import write_rows
from risk_matched_climb import fingerprint, matched_policy
from run_climb import REGIMES, dump, mission
from task_risk_climb import ARMS, PROTOCOL, apply_guard, compare


METHODS = ("outcome", "scenario128", "conditional")
FIELDS = ("admitted", "complete", "event", "battery_corridor", "flight", "fallback", "no_backup", "initiated",
          "battery", "corridor")
MEMBER_OFFSET = 403000
UPDATES = 43


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    dump(temporary, value)
    temporary.replace(path)


def case_seeds(stage, idx):
    base = PROTOCOL[f"{stage}_seed"] + idx * PROTOCOL["regime_stride"]
    return (base, *(base + PROTOCOL[k] for k in ("sensor_offset", "step_coin_offset", "launch_coin_offset")),
            base + MEMBER_OFFSET)


def inputs(previous, completeness):
    key = PROTOCOL["fit_seed"]
    context = TrainingContext(key, previous)
    short = read(completeness / "short_policies.json")[str(key)]
    guard = {arm: np.asarray(v) for arm, v in read(completeness / "mission-disjoint/launch_buffer.json").items()}
    return context, short, guard


def evaluate(batch, method, arm, context, policy, regime, noise, step_coins, draws, guard):
    if arm == "reject":
        return np.zeros((len(batch.state), len(FIELDS)), dtype=np.int8), []
    step = 0

    def selector(local):
        nonlocal step
        ids = local.block_id
        member_draws = draws[step, ids] if method == "conditional" else None
        evaluation = predict(local, context, member_draws, (method,))[method]
        coins = step_coins[step, ids]
        step += 1
        if arm == "transfer":
            return selected(method, policy, evaluation, coins)
        return apply_guard(local, context.fit, policy, evaluation, coins, guard[arm])

    _, steps, end = mission(batch, context.fit, None, None, regime, noise, method, selector=selector)
    battery = end["min_energy_wh"] < model.BATTERY_FLOOR_WH
    corridor = end["peak_cross_track_m"] > batch.half_width
    if not np.array_equal(battery | corridor, end["violation"]):
        raise ValueError("Independent battery and corridor counts disagree with the mission simulator")
    data = np.column_stack((np.ones(len(batch.state), dtype=bool), end["valid"],
                            end["violation"] | end["physical_violation"], end["violation"],
                            end["physical_violation"], end["fallback_count"] > 0,
                            end["reason"] == "no_backup", end["elapsed_s"] > 0, battery, corridor)).astype(np.int8)
    return data, steps


def trial(stage, idx, method, previous, completeness, output, policy=None, policy_hash=None, smoke=False):
    regime = REGIMES[idx]
    path = output / f"{stage}_{regime}_{method}.npz"
    trace = output / f"{stage}_{regime}_{method}_steps.csv.gz"
    if path.exists() and (stage != "test" or trace.exists()) and not smoke:
        saved = load_arrays(path)
        if stage == "test" and saved["policy_sha256"].item() != policy_hash:
            raise ValueError(f"Stored results were evaluated with a different policy: {path}")
        return saved
    context, short, guard = inputs(previous, completeness)
    n = 2 if smoke else PROTOCOL[f"{stage}_per_regime"]
    seed, noise, step_seed, task_seed, member_seed = case_seeds(stage, idx)
    batch = model.make_batch(seed, n, regime, mission=True)
    step_coins = np.random.default_rng(step_seed).random((UPDATES, n))
    draws = np.random.default_rng(member_seed).random((UPDATES, n, M)) if method == "conditional" else None
    names = ARMS if policy is None else {"transfer", policy["low"]["arm"], policy["high"]["arm"]}
    records, traces = {}, []
    start = perf_counter()
    for arm in sorted(names):
        records[arm], steps = evaluate(batch, method, arm, context, short[method], regime, noise, step_coins, draws, guard)
        if stage == "test":
            traces.extend({"arm": arm, "half_width_m": batch.half_width[row["block"]], **row} for row in steps)
    if policy is not None:
        use_high = np.random.default_rng(task_seed).random(n) < policy["p_high"]
        records["mixed"] = np.where(use_high[:, None], records[policy["high"]["arm"]], records[policy["low"]["arm"]])
        records["assigned_arm"] = np.where(use_high, policy["high"]["arm"], policy["low"]["arm"])
        records["policy_sha256"] = np.asarray(policy_hash)
    if not smoke:
        if traces:
            temporary_trace = trace.with_suffix(".tmp")
            write_rows(temporary_trace, traces)
            temporary_trace.replace(trace)
        save_arrays(path, records)
    print(stage, regime, method, f"{perf_counter() - start:.1f}s", flush=True)
    return records


def freeze(groups):
    total = PROTOCOL["calibration_per_regime"] * len(REGIMES)
    target = PROTOCOL["risk_target"]
    policies, counts = {}, {}
    for method in METHODS:
        matrix = np.array([np.sum([part[method][arm][:, [2, 1]].sum(axis=0) for part in groups], axis=0)
                           for arm in ARMS])
        options = [{"arm": arm} for arm in ARMS]
        reached = matrix[:, 0].max() / total >= target
        if reached:
            current = matched_policy(options, matrix, total, target)
        else:
            best = max(range(len(ARMS)), key=lambda i: (matrix[i, 1], -matrix[i, 0]))
            risk, completion = matrix[best] / total
            current = dict(low=options[best], high=options[best], p_high=0., endpoint_risks=[risk, risk],
                           calibration_expected_risk=risk, calibration_expected_valid=completion)
        policies[method] = dict(current, target_reachable=bool(reached))
        counts[method] = {arm: {"event": int(r), "complete": int(y)} for arm, (r, y) in zip(ARMS, matrix)}
    return {"policies": policies, "counts": counts}


def summarize(groups):
    methods = {m: {} for m in METHODS}
    paired = [{f"{m}_{mode}": block[m][mode] for m in METHODS for mode in ("transfer", "mixed")} for block in groups]
    for method in METHODS:
        for mode in ("transfer", "mixed"):
            data = np.concatenate([part[method][mode] for part in groups])
            row = dict(zip(FIELDS, (int(v) for v in data.sum(axis=0))))
            row["n"] = len(data)
            row["event_per_initiated"] = row["event"] / row["initiated"] if row["initiated"] else None
            row["complete_per_initiated"] = row["complete"] / row["initiated"] if row["initiated"] else None
            methods[method][mode] = row
    return {"methods": methods, "conditional_minus": {
        m: {mode: compare(paired, ("conditional", m), mode) for mode in ("transfer", "mixed")}
        for m in ("outcome", "scenario128")}}


def recorded_protocol(previous, completeness):
    stage_roles = {}
    for stage in ("calibration", "test"):
        stage_roles[stage] = {regime: dict(zip(("fixture", "sensor", "step_policy", "task_policy", "members"),
                                               case_seeds(stage, i))) for i, regime in enumerate(REGIMES)}
    seeds = [s for stages in stage_roles.values() for role in stages.values() for s in role.values()]
    if len(seeds) != len(set(seeds)):
        raise ValueError("A random stream is shared across a role, stage, or regime")
    source = Path(__file__).parent
    return {"e11_protocol_sha256": fingerprint(completeness / "mission-disjoint/mission_calibration_protocol.json"),
            "short_policies_sha256": fingerprint(completeness / "short_policies.json"),
            "guard_sha256": fingerprint(completeness / "mission-disjoint/launch_buffer.json"),
            "checkpoint_sha256": fingerprint(previous / f"fit_{PROTOCOL['fit_seed']}.joblib"),
            "methods": list(METHODS), "arms": list(ARMS), "fields": list(FIELDS), "seeds": stage_roles,
            "max_updates": UPDATES, "scenario_count": M, "risk_target": PROTOCOL["risk_target"],
            "risk_equivalence_margin": PROTOCOL["test_equivalence_margin"],
            "primary_comparison": "task-calibrated conditional minus outcome",
            "source_sha256": {file: fingerprint(source / file) for file in (
                "conditional_missions.py", "conditional_climb.py", "task_risk_climb.py", "run_climb.py",
                "climb_model.py", "climb_planners.py", "expand_climb.py", "expand_missions.py",
                "improve_climb.py", "risk_matched_climb.py")}}


def stage_jobs(pool, stage, previous, completeness, out, frozen=None, policy_hash=None):
    groups = [{} for _ in REGIMES]
    jobs = {pool.submit(trial, stage, i, m, previous, completeness, out,
                        frozen[m] if frozen else None, policy_hash): (i, m)
            for m in reversed(METHODS) for i in range(len(REGIMES))}
    for job in as_completed(jobs):
        i, method = jobs[job]
        groups[i][method] = job.result()
    return groups


def run(previous, completeness, output, workers):
    protocol = recorded_protocol(previous, completeness)
    protocol_file = output / "protocol.json"
    if protocol_file.exists():
        if read(protocol_file) != protocol:
            raise ValueError("The rolling study inputs differ from the frozen protocol")
    else:
        write_json(protocol_file, protocol)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        calibrated = stage_jobs(pool, "calibration", previous, completeness, output)
        frozen = freeze(calibrated)
        policy_file = output / "policies.json"
        if policy_file.exists():
            if read(policy_file) != frozen:
                raise ValueError("Frozen task policies changed on restart")
        else:
            write_json(policy_file, frozen)
        print("Three task policies frozen.", flush=True)
        tests = stage_jobs(pool, "test", previous, completeness, output, frozen["policies"], fingerprint(policy_file))
    write_json(output / "results.json", {"pooled": summarize(tests),
                                        "by_regime": {r: summarize([t]) for r, t in zip(REGIMES, tests)}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "run"))
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--completeness", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.stage == "smoke":
        for m in METHODS:
            records = trial("calibration", 0, m, a.previous, a.completeness, a.out, smoke=True)
            assert len(records) == len(ARMS) and all(x.shape == (2, len(FIELDS)) for x in records.values())
            assert np.array_equal(records["reject"], np.zeros((2, len(FIELDS)), dtype=np.int8))
    else:
        run(a.previous, a.completeness, a.out, a.workers)
