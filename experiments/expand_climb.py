"""Independently refit the climb policies and test stronger ensembles and ablations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

import climb_model as model
import climb_planners as planners
import improve_climb as improved
from risk_matched_climb import fingerprint, matched_policy, metrics, paired, policy_grid
from run_climb import REGIMES, dump


DESIGN = {
    "fit_seeds": [1014101, 1044101, 1074101],
    "train_per_regime": 2400,
    "calibration_per_regime": 3072,
    "test_per_regime": 3072,
    "stress_per_regime": 1536,
    "calibration_offset": 1000,
    "test_offset": 2000,
    "coin_offset": 3000,
    "stress_offset": 4000,
    "regime_stride": 79,
    "scenario_members": [32, 64, 128],
    "phase_sd_rad": [0.0, 0.5, 1.0],
    "calibration_target": 0.02,
    "risk_equivalence_margin": 0.005,
    "window_duration_s": 360,
    "checkpoints": 3,
    "candidates": 9,
    "timing_seed": 1207889,
    "timing_warmup": 6,
    "timing_calls": 64,
    "regimes": list(REGIMES),
}
MEMBERS = tuple(DESIGN["scenario_members"])
SCENARIOS = tuple(f"scenario{n}" for n in MEMBERS)
METHODS = ("outcome", *SCENARIOS, "risk_only", "prior_only")
CHUNK = 512


def reference(batch, fit):
    return model.rollout(batch, fit.menu, fit.checks, fit.duration, reference=True)


def nominal(batch, fit):
    return model.rollout(batch, fit.menu, fit.checks, fit.duration)


def make_split(seed, number, index):
    return model.make_batch(seed + DESIGN["regime_stride"] * index, number, REGIMES[index])


def chunks(batch):
    for start in range(0, len(batch.state), CHUNK):
        yield batch.take(slice(start, start + CHUNK))


def train_classifier(batch, fit, labels, seed):
    x = improved.features(batch, nominal(batch, fit), fit.menu)
    classifier = improved.HistGradientBoostingClassifier(
        max_iter=105, max_leaf_nodes=18, min_samples_leaf=45, learning_rate=.085,
        l2_regularization=1.8, early_stopping=False, random_state=seed,
    )
    classifier.fit(x.reshape(-1, x.shape[-1]), labels.ravel())
    if tuple(classifier.classes_) != (0, 1, 2):
        raise RuntimeError("Training did not contain all outcome classes")
    return classifier


def train(seed, out, protocol):
    t0 = perf_counter()
    path = out / f"fit_{seed}.joblib"
    if path.exists():
        record, fit, estimator, prior = joblib.load(path)
        if record != protocol:
            raise RuntimeError(f"Frozen fit does not match the registered protocol: {path}")
        return fit, estimator, prior
    batch = improved.mix(seed, DESIGN["train_per_regime"])
    menu = model.candidate_menu(DESIGN["candidates"])
    fit = planners.fit_model(batch, menu, DESIGN["checkpoints"], DESIGN["window_duration_s"],
                             MEMBERS[-1], seed + 6)
    estimator = train_classifier(batch, fit, improved.labels(reference(batch, fit)), seed)
    raw = replace(batch, forecast=batch.prior)
    prior = train_classifier(raw, fit, improved.labels(reference(raw, fit)), seed)
    temporary = path.with_suffix(".tmp")
    joblib.dump((protocol, fit, estimator, prior), temporary, compress=3)
    temporary.replace(path)
    print(f"fit {seed} finished in {perf_counter() - t0:.1f}s", flush=True)
    return fit, estimator, prior


def ensemble(batch, fit, sizes):
    """Propagate one residual bank, recording nested prefixes without duplicate rollouts."""
    windows = len(batch.state)
    n_candidates = len(fit.menu)
    risk = np.zeros((windows, n_candidates), dtype=np.int64)
    valid = np.zeros_like(risk)
    n_per_call = max(1, 2048 // windows)
    start = 0
    results = {}
    for size in sizes:
        while start < size:
            stop = min(start + n_per_call, size)
            indices = fit.scenario_idx[start:stop]
            count = len(indices)

            def tile(values):
                return np.tile(values, (count,) + (1,) * (values.ndim - 1))

            weather = (batch.forecast[None] + fit.residual[indices, None]).reshape(
                count * windows, batch.forecast.shape[1])
            weather[:, model.SUN] = np.clip(weather[:, model.SUN], .04, 1.0)
            aircraft = np.repeat(fit.aircraft[indices], windows, axis=0)
            inputs = model.Batch(weather, tile(batch.forecast), tile(batch.prior), aircraft,
                                 tile(batch.state), tile(batch.half_width),
                                 tile(batch.time_s), tile(batch.block_id))
            rollout = model.rollout(inputs, fit.menu, fit.checks, fit.duration,
                                    weather=weather, aircraft_override=aircraft, scenario_gust=True)
            outcome = improved.labels(rollout).reshape(count, windows, n_candidates)
            risk += np.count_nonzero(outcome == 2, axis=0)
            valid += np.count_nonzero(outcome == 1, axis=0)
            start = stop
        results[f"scenario{size}"] = valid / size, risk / size
    return results


def predict(batch, fit, estimator, prior, methods):
    normal = nominal(batch, fit)
    values = {}
    sizes = [n for n in MEMBERS if f"scenario{n}" in methods]
    for method, pair in ensemble(batch, fit, sizes).items():
        values[method] = normal, pair
    if any(name in methods for name in ("outcome", "risk_only", "same_screen_cost")):
        pair = improved.probabilities(estimator, batch, normal, fit.menu)
        for name in ("outcome", "risk_only", "same_screen_cost"):
            if name in methods:
                values[name] = normal, pair
    if "prior_only" in methods:
        raw = replace(batch, forecast=batch.prior)
        raw_nominal = nominal(raw, fit)
        values["prior_only"] = raw_nominal, improved.probabilities(prior, raw, raw_nominal, fit.menu)
    return values


def grid(method):
    if method in SCENARIOS:
        return policy_grid("scenario_rank", int(method[8:]))
    options = policy_grid("outcome", MEMBERS[0])
    if method == "risk_only":
        return [option for option in options if option.get("penalty", 0.0) == 0.0]
    return options


def choose(method, option, pred):
    nominal_rollout, probabilities = pred
    if option.get("decline_all"):
        return np.full(len(nominal_rollout.preflight_ok), -1, dtype=np.int8)
    if method in ("risk_only", "same_screen_cost"):
        allowed = nominal_rollout.preflight_ok & (probabilities[1] <= option["limit"])
        choice = np.argmin(np.where(allowed, nominal_rollout.cost_wh, np.inf), axis=1)
        return np.where(allowed.any(axis=1), choice, -1).astype(np.int8)
    return improved.selection(nominal_rollout, probabilities, option)[0].astype(np.int8)


def optimal_mixture(options, counts, total):
    target = DESIGN["calibration_target"]
    if counts[:, 0].max() / total >= target:
        result = matched_policy(options, counts, total, target)
        result["target_reachable"] = True
        return result
    # If the risk grid cannot reach the target, retain its best deterministic feasible policy.
    index = max(range(len(options)), key=lambda j: (counts[j, 1], -counts[j, 0]))
    risk, valid = counts[index] / total
    return dict(low=options[index], high=options[index], p_high=0.0,
                endpoint_risks=[risk, risk], calibration_expected_risk=risk,
                calibration_expected_valid=valid, target_reachable=False)


def calibrate_regime(seed, index, out, fit, estimator, prior):
    path = out / f"calibration_{seed}_{REGIMES[index]}.npz"
    if path.exists():
        return load_arrays(path)
    count = DESIGN["calibration_per_regime"]
    batch = make_split(seed + DESIGN["calibration_offset"], count, index)
    options = {method: grid(method) for method in METHODS}
    scores = {method: np.zeros((len(options[method]), 2), dtype=np.int64) for method in METHODS}
    t0 = perf_counter()
    for section in chunks(batch):
        labels = improved.labels(reference(section, fit))
        prior_labels = improved.labels(reference(replace(section, forecast=section.prior), fit))
        row = np.arange(len(labels))
        predictions = predict(section, fit, estimator, prior, METHODS)
        for method, policies in options.items():
            truth = prior_labels if method == "prior_only" else labels
            for j, policy in enumerate(policies):
                choice = choose(method, policy, predictions[method])
                event = truth[row, np.maximum(choice, 0)]
                scores[method][j] += np.count_nonzero((choice >= 0) & (event == 2)), \
                                     np.count_nonzero((choice >= 0) & (event == 1))
    save_arrays(path, scores)
    print(f"calibration {seed} {REGIMES[index]}: {perf_counter() - t0:.1f}s", flush=True)
    return scores


def selected(method, policy, prediction, coins):
    low = choose(method, policy["low"], prediction)
    if policy["p_high"] == 0.0:
        return low
    high = choose(method, policy["high"], prediction)
    return np.where(coins < policy["p_high"], high, low)


def outcomes(index, ref):
    rows = (np.arange(len(index)), np.maximum(index, 0))
    labels = improved.labels(ref)
    dispatched = index >= 0
    event = labels[rows]
    return np.column_stack((
        index, dispatched & (event == 1), dispatched & (event == 2),
        dispatched & (ref.segment_min[rows + (0,)] < 0),
        dispatched & (ref.segment_min[rows + (1,)] < 0),
        dispatched & ~ref.flight_ok[rows], dispatched & ~ref.task_ok[rows],
        (labels == 1).any(axis=1),
    )).astype(np.int8)


def evaluate(batch, fit, estimator, prior, method_policies, coins, increments=None):
    grouped = {method: [] for method in method_policies}
    for section in chunks(batch):
        visible = section
        if increments is not None:
            weather = section.forecast.copy()
            previous = section.prior.copy()
            weather[:, 11] += increments[section.block_id]
            previous[:, 11] += increments[section.block_id]
            visible = replace(section, forecast=weather, prior=previous)
        ref = reference(visible, fit)
        prior_ref = reference(replace(visible, forecast=visible.prior), fit) if "prior_only" in method_policies else None
        predictions = predict(visible, fit, estimator, prior, method_policies)
        for name, policy in method_policies.items():
            choice = selected(name, policy, predictions[name], coins[section.block_id])
            grouped[name].append(outcomes(choice, prior_ref if name == "prior_only" else ref))
    return {name: np.concatenate(sets) for name, sets in grouped.items()}


def save_arrays(path, data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **data)
    temporary.replace(path)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def test_regime(seed, index, out, fit, estimator, prior, policies):
    path = out / f"test_{seed}_{REGIMES[index]}.npz"
    if path.exists():
        return load_arrays(path)
    t0 = perf_counter()
    batch = make_split(seed + DESIGN["test_offset"], DESIGN["test_per_regime"], index)
    coins = np.random.default_rng(seed + DESIGN["coin_offset"] + index).random(len(batch.state))
    diagnostic = dict(policies, same_screen_cost=policies["outcome"])
    results = evaluate(batch, fit, estimator, prior, diagnostic, coins)
    if not np.array_equal(results["outcome"][:, 0] >= 0, results["same_screen_cost"][:, 0] >= 0):
        raise RuntimeError("Ranking-only diagnostic changed the set of dispatched windows")
    save_arrays(path, results)
    print(f"held-out {seed} {REGIMES[index]}: {perf_counter()-t0:.1f}s", flush=True)
    return results


def stress_regime(seed, index, out, fit, estimator, prior, policies):
    path = out / f"stress_{seed}_{REGIMES[index]}.npz"
    if path.exists():
        return load_arrays(path)
    t0 = perf_counter()
    n = DESIGN["stress_per_regime"]
    batch = make_split(seed + DESIGN["test_offset"], DESIGN["test_per_regime"], index)
    coins = np.random.default_rng(seed + DESIGN["coin_offset"] + index).random(len(batch.state))
    batch = batch.take(slice(0, n))
    perturbations = np.random.default_rng(seed + DESIGN["stress_offset"] + index).normal(size=n)
    selected_policies = {key: policies[key] for key in ("outcome", "scenario32", "scenario128")}
    base = load_arrays(out / f"test_{seed}_{REGIMES[index]}.npz")
    results = {f"0.0_{key}": base[key][:n] for key in selected_policies}
    for sd in DESIGN["phase_sd_rad"][1:]:
        conditions = evaluate(batch, fit, estimator, prior, selected_policies, coins, sd * perturbations)
        results.update({f"{sd}_{key}": values for key, values in conditions.items()})
    save_arrays(path, results)
    print(f"phase stress {REGIMES[index]}: {perf_counter() - t0:.1f}s", flush=True)
    return results


def summarize(groups):
    names = tuple(groups[0])
    return {
        "methods": {m: metrics(groups, m) for m in names},
        "paired_outcome_vs": {m: paired(groups, m) for m in names if m != "outcome"},
    }


def timing(fit, estimator, prior, policies):
    # Each method uses the exact online counterpart, without shared computation from another method.
    warm, number = DESIGN["timing_warmup"], DESIGN["timing_calls"]
    fixture = model.make_batch(DESIGN["timing_seed"], warm + number, model.ORDINARY)
    times = {m: [] for m in METHODS}
    for i in range(warm + number):
        batch = fixture.take(slice(i, i + 1))
        coin = np.array([(i + .5) / (warm + number)])
        cycle = i % len(METHODS)
        for m in METHODS[cycle:] + METHODS[:cycle]:
            started = perf_counter()
            values = predict(batch, fit, estimator, prior, (m,))
            selected(m, policies[m], values[m], coin)
            elapsed = (perf_counter() - started) * 1000
            if i >= warm:
                times[m].append(elapsed)
    return {m: {"n": number, "median_ms": np.median(t), "p95_ms": np.quantile(t, .95), "samples_ms": t}
            for m, t in times.items()}


def run(out, workers):
    modules = ("expand_climb.py", "climb_model.py", "climb_planners.py", "improve_climb.py",
               "risk_matched_climb.py", "run_climb.py")
    protocol = {**DESIGN, "source_sha256": {m: fingerprint(Path(__file__).with_name(m)) for m in modules},
                "online_timing_threads": 1}
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise RuntimeError("Output directory contains an incompatible protocol")
    dump(protocol_path, protocol)
    seeds = DESIGN["fit_seeds"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {seed: pool.submit(train, seed, out, protocol) for seed in seeds}
        fits = {seed: future.result() for seed, future in futures.items()}
        cal_jobs = {seed: [pool.submit(calibrate_regime, seed, index, out, *fits[seed])
                           for index in range(len(REGIMES))] for seed in seeds}
        all_cal = {seed: [job.result() for job in jobs] for seed, jobs in cal_jobs.items()}
        total = DESIGN["calibration_per_regime"] * len(REGIMES)
        policies = {seed: {
            method: optimal_mixture(grid(method), np.sum([g[method] for g in all_cal[seed]], axis=0), total)
            for method in METHODS
        } for seed in seeds}
        frozen_path = out / "policies.json"
        if frozen_path.exists():
            previous = json.loads(frozen_path.read_text(encoding="utf-8"))
            if previous != {str(seed): values for seed, values in policies.items()}:
                raise RuntimeError("Recomputed policy does not match the saved frozen policy")
        dump(frozen_path, policies)
        print("All operating policies frozen before evaluating holdout windows.", flush=True)
        jobs = {seed: [pool.submit(test_regime, seed, index, out, *fits[seed], policies[seed])
                       for index in range(len(REGIMES))] for seed in seeds}
        # Save and report independent blocks before starting any phase-shift diagnostics.
        tests = {seed: [job.result() for job in waves] for seed, waves in jobs.items()}
        by_model = {seed: summarize(blocks) for seed, blocks in tests.items()}
        combined = summarize([block for fit in tests.values() for block in fit])
        dump(out / "heldout.json", {"by_refit": by_model, "pooled": combined})
        print("Held-out comparisons complete.", flush=True)
        seed = seeds[0]
        jobs = [pool.submit(stress_regime, seed, i, out, *fits[seed], policies[seed])
                for i in range(len(REGIMES))]
        stress = [job.result() for job in jobs]
        by_shift = {}
        for sd in DESIGN["phase_sd_rad"]:
            groups = [{key.split("_", 1)[1]: value for key, value in g.items() if key.startswith(f"{sd}_")}
                      for g in stress]
            by_shift[str(sd)] = summarize(groups)
        dump(out / "stress.json", by_shift)
    dump(out / "timing.json", timing(*fits[seeds[0]], policies[seeds[0]]))
    print("Stress tests and timing complete.", flush=True)


def smoke():
    batch = model.make_batch(1975001, 19, model.FRONT)
    fit = planners.fit_model(batch, model.candidate_menu(9), 3, 360, 19, 1975007)
    for size, (useful, risk) in (ensemble(batch, fit, (4, 8, 19))).items():
        n = int(size[8:])
        old = planners.predictions(batch, replace(fit, scenario_idx=fit.scenario_idx[:n]), ("scenario_rank",))
        assert np.array_equal(old.scenario_useful, useful)
        assert np.array_equal(old.scenario_segment_risk, risk)
    assert len(grid("risk_only")) < len(grid("outcome"))
    assert outcomes(np.full(len(batch.state), -1), reference(batch, fit))[:, 1:7].sum() == 0
    print("Nested ensembles match the original simulator for every candidate; abstention checked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke()
    elif args.out is None:
        parser.error("--out is required for the full run")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        run(args.out, args.workers)
