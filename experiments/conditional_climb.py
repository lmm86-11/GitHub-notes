"""Compare fixed, resampled and forecast-conditioned full-segment scenario banks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy.spatial import cKDTree

import climb_model as model
import improve_climb as improved
from expand_climb import (chunks, ensemble, grid, make_split, nominal, optimal_mixture,
                          outcomes, reference, save_arrays, selected, summarize)
from risk_matched_climb import fingerprint
from run_climb import REGIMES, dump


METHODS = ("outcome", "scenario128", "resampled", "conditional")
DESIGN = {
    "refits": [1014101, 1044101, 1074101],
    "calibration_per_regime": 1024,
    "test_per_regime": 1536,
    "calibration_seed": 1288101,
    "test_seed": 1338101,
    "refit_stride": 1000,
    "regime_stride": 79,
    "sampling_offset": 140000,
    "coin_offset": 180000,
    "conditional_neighborhood": 512,
    "scenario_count": 128,
    "covariates": list(model.WEATHER_COLUMNS[:11]),
    "risk_target": .02,
    "timing_seed": 1508401,
    "timing_calls": 64,
    "timing_warmup": 6,
    "regimes": list(REGIMES),
}
K = DESIGN["conditional_neighborhood"]
M = DESIGN["scenario_count"]


class TrainingContext:
    def __init__(self, seed, previous):
        info, self.fit, self.estimator, _ = joblib.load(previous / f"fit_{seed}.joblib")
        batch = improved.mix(seed, info["train_per_regime"])
        residual = batch.weather - batch.forecast
        residual[:, 11] = 0.0
        if not (np.array_equal(residual, self.fit.residual) and
                np.array_equal(batch.aircraft, self.fit.aircraft)):
            raise RuntimeError("The indexed training data do not match the stored scenario bank")
        self.forecast_scale = np.maximum(batch.forecast[:, :11].std(axis=0), 1e-8)
        self.forecasts = batch.forecast[:, :11] / self.forecast_scale
        self.tree = cKDTree(self.forecasts)

    def indices(self, batch, draws, method):
        if method == "resampled":
            return (draws * len(self.forecasts)).astype(np.intp)
        _, neighbors = self.tree.query(batch.forecast[:, :11] / self.forecast_scale, k=K)
        return np.take_along_axis(neighbors, (draws * K).astype(np.intp), axis=1)


def member_outcomes(batch, fit, bank):
    n = len(batch.state)
    c = len(fit.menu)
    risk = np.zeros((n, c), dtype=np.int64)
    valid = np.zeros_like(risk)
    member_chunk = max(1, 2048 // n)
    for start in range(0, bank.shape[1], member_chunk):
        ids = bank[:, start:start + member_chunk].T
        width = len(ids)

        def tile(values):
            return np.tile(values, (width,) + (1,) * (values.ndim - 1))

        weather = (batch.forecast[None] + fit.residual[ids]).reshape(width * n, -1)
        weather[:, model.SUN] = np.clip(weather[:, model.SUN], .04, 1.)
        aircraft = fit.aircraft[ids].reshape(width * n, -1)
        inputs = model.Batch(weather, tile(batch.forecast), tile(batch.prior), aircraft,
                             tile(batch.state), tile(batch.half_width), tile(batch.time_s),
                             tile(batch.block_id))
        roll = model.rollout(inputs, fit.menu, fit.checks, fit.duration, weather=weather,
                             aircraft_override=aircraft, scenario_gust=True)
        events = improved.labels(roll).reshape(width, n, c)
        valid += np.count_nonzero(events == 1, axis=0)
        risk += np.count_nonzero(events == 2, axis=0)
    return valid / bank.shape[1], risk / bank.shape[1]


def predict(batch, context, draws, methods):
    fit = context.fit
    rollout = nominal(batch, fit)
    probabilities = {}
    if "outcome" in methods:
        probabilities["outcome"] = improved.probabilities(context.estimator, batch, rollout, fit.menu)
    if "scenario128" in methods:
        probabilities.update(ensemble(batch, fit, (128,)))
    for method in ("resampled", "conditional"):
        if method in methods:
            bank = context.indices(batch, draws, method)
            probabilities[method] = member_outcomes(batch, fit, bank)
    return {method: (rollout, probabilities[method]) for method in methods}


def config_grid(method):
    return grid("outcome" if method == "outcome" else "scenario128")


def calibration_counts(batch, context, draws):
    options = {m: config_grid(m) for m in METHODS}
    counts = {m: np.zeros((len(options[m]), 2), dtype=np.int64) for m in METHODS}
    for small in chunks(batch):
        prepared = predict(small, context, draws[small.block_id], METHODS)
        gold = improved.labels(reference(small, context.fit))
        j = np.arange(len(gold))
        for m, configs in options.items():
            nominal_rollout, prob = prepared[m]
            for i, rule in enumerate(configs):
                if rule.get("decline_all"):
                    continue
                choice = improved.selection(nominal_rollout, prob, rule)[0]
                selected_gold = gold[j, np.maximum(choice, 0)]
                counts[m][i] += (
                    np.count_nonzero((choice >= 0) & (selected_gold == 2)),
                    np.count_nonzero((choice >= 0) & (selected_gold == 1)),
                )
    return counts


def evaluate(batch, context, draws, coins, policy):
    result = {m: [] for m in policy}
    for small in chunks(batch):
        prepared = predict(small, context, draws[small.block_id], policy)
        gold = reference(small, context.fit)
        for method, p in policy.items():
            decision = selected(method, p, prepared[method], coins[small.block_id])
            result[method].append(outcomes(decision, gold))
    return {m: np.concatenate(records) for m, records in result.items()}


def block(stage, i, j, previous, out, policy=None):
    seed = DESIGN["refits"][i]
    path = out / f"{stage}_{seed}_{REGIMES[j]}.npz"
    context = TrainingContext(seed, previous)
    base = DESIGN[f"{stage}_seed"] + i * DESIGN["refit_stride"]
    # This mapping keeps the exact same simulator windows and independent policy draws on a retry.
    n = DESIGN[f"{stage}_per_regime"]
    batch = make_split(base, n, j)
    raw_seed = base + j * DESIGN["regime_stride"]
    lane = np.random.default_rng(raw_seed + DESIGN["sampling_offset"]).random((n, M))
    coins = np.random.default_rng(raw_seed + DESIGN["coin_offset"]).random(n)
    start = perf_counter()
    if stage == "calibration":
        values = calibration_counts(batch, context, lane)
    else:
        values = evaluate(batch, context, lane, coins, policy)
    save_arrays(path, values)
    print(stage, seed, REGIMES[j], f"{perf_counter()-start:.1f}s", flush=True)
    return values


def run(previous, out, workers):
    recorded = {**DESIGN, "methods": METHODS,
                "checkpoint_sha256": {str(s): fingerprint(previous / f"fit_{s}.joblib")
                                      for s in DESIGN["refits"]},
                "code_sha256": {name: fingerprint(Path(__file__).with_name(name))
                                 for name in ("conditional_climb.py", "climb_model.py", "expand_climb.py",
                                              "improve_climb.py", "climb_planners.py", "risk_matched_climb.py")}}
    protocol_path = out / "short_protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != recorded:
        # A JSON round trip preserves lists for design keys and methods.
        normalized = json.loads(json.dumps(recorded))
        if json.loads(protocol_path.read_text(encoding="utf-8")) != normalized:
            raise ValueError("Incompatible recorded short-window protocol")
    dump(protocol_path, recorded)
    n = len(REGIMES)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        calibration = [[pool.submit(block, "calibration", i, j, previous, out) for j in range(n)]
                       for i in range(len(DESIGN["refits"]))]
        all_cal = [[future.result() for future in row] for row in calibration]
        total = DESIGN["calibration_per_regime"] * n
        policies = {str(s): {m: optimal_mixture(config_grid(m), np.sum([b[m] for b in per_fit], axis=0), total)
                             for m in METHODS}
                    for s, per_fit in zip(DESIGN["refits"], all_cal)}
        dump(out / "short_policies.json", policies)
        jobs = [[pool.submit(block, "test", i, j, previous, out, policies[str(s)])
                 for j in range(n)] for i, s in enumerate(DESIGN["refits"])]
        results = [[future.result() for future in row] for row in jobs]
    dump(out / "short_test.json", {
        "by_refit": {str(s): summarize(row) for s, row in zip(DESIGN["refits"], results)},
        "pooled": summarize([b for row in results for b in row]),
    })


def run_timing(previous, out):
    policies = json.loads((out / "short_policies.json").read_text(encoding="utf-8"))
    seed = DESIGN["refits"][0]
    context = TrainingContext(seed, previous)
    warm, repeats = DESIGN["timing_warmup"], DESIGN["timing_calls"]
    fixtures = model.make_batch(DESIGN["timing_seed"], warm + repeats)
    rng = np.random.default_rng(DESIGN["timing_seed"] + 7)
    samples = {m: [] for m in METHODS}
    for i in range(len(fixtures.state)):
        batch = fixtures.take(slice(i, i+1))
        coin = rng.random(1)
        draws = rng.random((1, M))
        start_method = i % len(METHODS)
        for m in METHODS[start_method:] + METHODS[:start_method]:
            stamp = perf_counter()
            values = predict(batch, context, draws, (m,))
            selected(m, policies[str(seed)][m], values[m], coin)
            elapsed = (perf_counter() - stamp) * 1000
            if i >= warm:
                samples[m].append(elapsed)
    dump(out / "short_timing.json", {
        m: {"n": len(values), "median_ms": np.median(values), "p95_ms": np.quantile(values, .95),
            "samples_ms": values} for m, values in samples.items()
    })


def smoke(previous):
    ctx = TrainingContext(DESIGN["refits"][0], previous)
    sample = model.make_batch(1987101, 13)
    identical = np.broadcast_to(ctx.fit.scenario_idx[:M], (len(sample.state), M))
    actual = member_outcomes(sample, ctx.fit, identical)
    expected = ensemble(sample, ctx.fit, (128,))["scenario128"]
    assert all(np.array_equal(a,b) for a, b in zip(actual, expected))
    lane = np.random.default_rng(1987107).random((len(sample.state), M))
    a = ctx.indices(sample, lane, "conditional")
    b = ctx.indices(sample, lane, "resampled")
    assert a.shape == b.shape == (13, M) and not np.array_equal(a, b)
    print("Rollout equality and independent bank checks passed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "run", "timing"))
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "run":
        run(args.previous, args.out, args.workers)
    elif args.stage == "timing":
        run_timing(args.previous, args.out)
    else:
        smoke(args.previous)
