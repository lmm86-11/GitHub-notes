"""Distinguish task admission from execution using the exact first rolling update."""

import json
import joblib
import numpy as np

import climb_model as model
from check_completeness import P, TASK, read
from expand_climb import load_arrays, predict, save_arrays, selected
from run_climb import REGIMES, dump, update_local_observation
from task_risk_climb import METHODS, PROTOCOL, apply_guard


def first_step(local, selection, fit):
    backup = selection < 0
    executable = ~backup
    if backup.any():
        control = np.broadcast_to([0., 19., 19., 0.], (int(backup.sum()), 1, 4)).copy()
        dt = fit.duration / fit.checks
        result = model.rollout(local.take(backup), control, fit.checks, fit.duration, stop_after=1,
                               execution_seconds=dt)
        executable[backup] = result.flight_ok[:, 0] & (result.segment_min[:, 0] >= 0).all(axis=1)
    return executable


def recheck():
    seed = str(PROTOCOL["fit_seed"])
    _, fit, estimator, prior = joblib.load(P / f"fit_{seed}.joblib")
    policies = read(P / "policies.json")[seed]
    buffers = {key: np.array(v) for key, v in read(TASK / "launch_buffer.json").items()}
    frozen = read(TASK / "launch_policies.json")["rules"]
    totals = {m: {key: {"initiated": 0, "admitted": 0, "events": 0, "completion": 0}
                  for key in ("transfer", "mixed")} for m in METHODS}
    n = PROTOCOL["test_per_regime"]
    for i, regime in enumerate(REGIMES):
        seed = PROTOCOL["test_seed"] + i * PROTOCOL["regime_stride"]
        batch = model.make_batch(seed, n, regime, mission=True)
        local = update_local_observation(batch, np.random.default_rng(seed + PROTOCOL["sensor_offset"]),
                                         55 if regime == model.DELAY else 5)
        step_coins = np.random.default_rng(seed + PROTOCOL["step_coin_offset"]).random(n)
        task_coins = np.random.default_rng(seed + PROTOCOL["launch_coin_offset"]).random(n)
        observed = load_arrays(TASK / f"mission_test_{regime}.npz")
        records = {}
        for m in METHODS:
            inputs = predict(local, fit, estimator, prior, (m,))[m]
            p = frozen[m]
            starts = {"reject": np.zeros(n, dtype=bool),
                      "transfer": first_step(local, selected(m, policies[m], inputs, step_coins), fit)}
            for arm in {p["low"]["arm"], p["high"]["arm"]} - starts.keys():
                choice = apply_guard(local, fit, policies[m], inputs, step_coins, buffers[arm])
                starts[arm] = first_step(local, choice, fit)
            starts["mixed"] = np.where(task_coins < p["p_high"], starts[p["high"]["arm"]], starts[p["low"]["arm"]])
            for mode, sums in totals[m].items():
                start = starts[mode]
                actual = observed[f"{m}_{mode}"]
                assert not np.any(actual[~start, 1:6])
                assert not np.any(start & (actual[:, 0] == 0))
                assert np.all(actual[(~start) & (actual[:, 0] != 0), 6])
                sums["initiated"] += int(start.sum())
                sums["admitted"] += int(actual[:, 0].sum())
                sums["events"] += int(actual[:, 2].sum())
                sums["completion"] += int(actual[:, 1].sum())
                records[f"{m}_{mode}"] = start
        save_arrays(TASK / f"mission_first_step_{regime}.npz", records)
    for methods in totals.values():
        for entry in methods.values():
            entry["event_per_initiated"] = entry["events"] / entry["initiated"]
            entry["completion_per_initiated"] = entry["completion"] / entry["initiated"]
    dump(TASK / "mission_initiation.json", totals)
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    recheck()
