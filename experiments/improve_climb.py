"""Evaluate a state-conditioned candidate outcome model in the climb simulator."""
import argparse
import json
from pathlib import Path
from time import perf_counter, perf_counter_ns

from run_climb import (REGIMES, attach_rows, difference_joint, dump, mission, save_rows,
                       stats_dict)

import joblib
import numpy as np
from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401
from sklearn.ensemble import HistGradientBoostingClassifier

import climb_model as model
import climb_planners as planners
import weather_replay


BASELINES = ("nominal", "joint", "marginal_tuned", "scenario")
METHODS = BASELINES + ("scenario_rank", "rank_only", "outcome")
RISK_LEVELS = (.01, .02, .05)
LIMITS = (.0025, .005, .01, .015, .02, .03, .04, .05, .065, .08, .10,
          .125, .15, .175, .20, .25, .30, .40, .55, .80, 1.)
PENALTIES = (0., .5, 1., 2., 4.)
SAFER_WITH_PENALTY = (.05, .10, .15, .20, .30, .40, .55, .80, 1.)
DURATION = 360
CHECKS = 3
SEED = 835087
TEST_SEEDS = (862471, 879883)
TEST_PER_REGIME = 1600


def mix(seed, counts):
    batches = [model.make_batch(seed + i * 23, counts, regime)
               for i, regime in enumerate(REGIMES)]
    fields = model.Batch.__dataclass_fields__
    columns = [np.concatenate([getattr(batch, key) for batch in batches])
               for key in fields]
    columns[-1] = np.arange(len(columns[0]))
    return model.Batch(*columns)


def features(batch, nominal, menu):
    """Only planner-visible fields and nominal rollout outputs are used."""
    state = batch.state[:, None, :]
    n, a = nominal.cost_wh.shape
    width = batch.half_width[:, None]
    path = nominal.end
    times = np.broadcast_to(batch.time_s[:, None, None], (n, a, 1)) / 300
    scaled_margins = nominal.margins / np.array([100., 300., 300.])
    drift = batch.forecast - batch.prior

    def as_candidates(x):
        return np.broadcast_to(x, (n, a, x.shape[-1]))

    contents = (
        as_candidates(state[..., [model.Y, model.Z, model.SOC, model.VA, model.VYA]]
                      / np.array([300., 10000., 700., 21., 10.])),
        as_candidates(width[..., None] / 350.),
        as_candidates(batch.forecast[:, None, :12]),
        as_candidates(drift[:, None, [model.WX, model.WY, model.SUN]]),
        as_candidates(menu[None]),
        times, scaled_margins.reshape(n, a, -1),
        np.stack((
            (path[..., model.X] - state[..., model.X]) / 4000.,
            (path[..., model.Z] - state[..., model.Z]) / 240.,
            path[..., model.Y] / width,
            nominal.peak_deviation / width,
            nominal.cost_wh / 120.,
            nominal.minimum_power_margin / 700.,
            nominal.minimum_airspeed_margin / 6.,
        ), axis=-1),
    )
    return np.concatenate(contents, axis=-1)


def labels(reference):
    violation = (reference.segment_min < 0).any(axis=2)
    useful = reference.preflight_ok & ~violation
    return np.where(violation, 2, useful.astype(np.int8))


def probabilities(classifier, batch, nominal, menu):
    x = features(batch, nominal, menu)
    n, a, f = x.shape
    p = classifier.predict_proba(x.reshape(-1, f)).reshape(n, a, -1)
    return p[..., 1], p[..., 2]


def selection(nominal, probability, settings, allowed=None):
    useful, risk = probability
    if allowed is None:
        allowed = nominal.preflight_ok & (risk <= settings["limit"])
    value = useful - settings.get("penalty", 0.) * risk
    # Nominal cost breaks exact score ties at negligible numerical scale.
    value = value - 1e-10 * nominal.cost_wh
    idx = np.argmax(np.where(allowed, value, -np.inf), axis=1)
    return np.where(allowed.any(axis=1), idx, -1), allowed, None


def optimize(pred, truth, prob):
    candidates = [(limit, 0.) for limit in LIMITS]
    candidates += [(limit, penalty) for limit in SAFER_WITH_PENALTY
                   for penalty in PENALTIES if penalty > 0]
    trials = []
    for limit, penalty in candidates:
        option = {"limit": limit, "penalty": penalty}
        result = planners.outcomes(*selection(pred.nominal, prob, option), truth)
        trials.append((option, float(result["violation"].mean()),
                       float(result["valid"].mean())))
    result = {}
    for budget in RISK_LEVELS:
        contenders = [item for item in trials if item[1] <= budget]
        default = ({"limit": -1., "penalty": 0.}, 0., 0.)
        option, adverse, useful = max(contenders, key=lambda x: (x[2], -x[1]),
                                      default=default)
        result[str(budget)] = dict(option, dev_risk=adverse, dev_valid=useful)
    return result


def decisions(fit, cal, pred, prob, policy, bucket, method):
    if method == "outcome":
        return selection(pred.nominal, prob, policy["outcome"][bucket])
    if method == "scenario_rank":
        scenario = (pred.scenario_useful, pred.scenario_segment_risk)
        return selection(pred.nominal, scenario, policy["scenario_rank"][bucket])
    chosen = "joint" if method == "rank_only" else method
    old = planners.choose(fit, cal, pred, policy[chosen][bucket])
    if method == "rank_only":
        return selection(pred.nominal, prob, {}, allowed=old[1])
    return old


def develop(args):
    t0 = perf_counter()
    menu = model.candidate_menu(9)
    train = mix(SEED, args.train_per_regime)
    fit = planners.fit_model(train, menu, CHECKS, DURATION, 32, SEED + 6)
    nominal = model.rollout(train, menu, CHECKS, DURATION)
    truth = model.rollout(train, menu, CHECKS, DURATION, reference=True)
    x_fit = features(train, nominal, menu)
    y_fit = labels(truth)
    classifier = HistGradientBoostingClassifier(
        max_iter=105, max_leaf_nodes=18, min_samples_leaf=45,
        learning_rate=.085, l2_regularization=1.8, early_stopping=False,
        random_state=SEED,
    )
    classifier.fit(x_fit.reshape(-1, x_fit.shape[-1]), y_fit.ravel())
    assert np.array_equal(classifier.classes_, [0, 1, 2])
    calibration = planners.calibrate(mix(SEED + 300, args.cal_per_regime), fit)
    development = mix(SEED + 700, args.dev_per_regime)
    pred = planners.predictions(development, fit, BASELINES + ("scenario_rank",))
    truth = model.rollout(development, menu, CHECKS, DURATION, reference=True)
    prob = probabilities(classifier, development, pred.nominal, menu)
    policy = planners.choose_on_development(
        fit, calibration, pred, truth, BASELINES, RISK_LEVELS,
        planners.DEVELOPMENT_COVERAGE,
    )
    policy["outcome"] = optimize(pred, truth, prob)
    policy["scenario_rank"] = optimize(pred, truth, (pred.scenario_useful, pred.scenario_segment_risk))
    info = {"fit_seed": SEED, "calibration_seed": SEED + 300,
            "development_seed": SEED + 700, "test_seeds": TEST_SEEDS,
            "test_per_regime": TEST_PER_REGIME, "fit_per_regime": args.train_per_regime,
            "cal_per_regime": args.cal_per_regime, "dev_per_regime": args.dev_per_regime,
            "primary_risk": .02, "maximum_paired_risk_rise": .01,
            "target_valid_gain": .05, "settings": policy}
    dump(args.out / "frozen.json", info)
    joblib.dump((fit, calibration, classifier, policy), args.out / "fit.joblib", compress=3)
    print("Fitted, calibrated and froze policies", round(perf_counter() - t0, 1), "s",
          flush=True)
    for name in METHODS:
        result = planners.outcomes(
            *decisions(fit, calibration, pred, prob, policy, "0.02", name), truth
        )
        print(name, "dev effective", f"{result['valid'].mean():.3%}",
              "dev violation", f"{result['violation'].mean():.3%}", flush=True)


def evaluate_batch(batch, fit, cal, classifier, policy):
    pred = planners.predictions(batch, fit, BASELINES + ("scenario_rank",))
    reference = model.rollout(batch, fit.menu, fit.checks, fit.duration, reference=True)
    prob = probabilities(classifier, batch, pred.nominal, fit.menu)
    # Predictions must be unchanged if simulator-only truth fields are replaced.
    hidden = model.Batch(batch.weather[::-1], batch.forecast, batch.prior,
                         batch.aircraft[::-1], batch.state, batch.half_width,
                         batch.time_s, batch.block_id)
    masked_prediction = model.rollout(hidden, fit.menu, fit.checks, fit.duration)
    off = probabilities(classifier, hidden, masked_prediction, fit.menu)
    assert np.array_equal(prob[0], off[0]) and np.array_equal(prob[1], off[1])
    return {
        str(risk): {
            m: planners.outcomes(
                *decisions(fit, cal, pred, prob, policy, str(risk), m), reference
            )
            for m in METHODS
        } for risk in RISK_LEVELS
    }


def summarize(raw):
    result = {method: stats_dict(data) for method, data in raw.items()}
    result["outcome_paired_vs"] = {
        m: difference_joint(raw["outcome"], v, 1759)
        for m, v in raw.items() if m != "outcome"
    }
    return result


def score_test(args, fit, calibration, classifier, policy):
    frozen = json.loads((args.out / "frozen.json").read_text(encoding="utf-8"))
    if frozen["test_seeds"] != list(TEST_SEEDS) or frozen["test_per_regime"] != TEST_PER_REGIME:
        raise RuntimeError("Frozen test design does not match the benchmark")
    summary, rows = {}, []
    for split, seed in enumerate(TEST_SEEDS):
        name = f"test_{split + 1}"
        summary[name] = {}
        groups = []
        for i, regime in enumerate(REGIMES):
            batch = model.make_batch(seed + i * 79, TEST_PER_REGIME, regime)
            raw = evaluate_batch(batch, fit, calibration, classifier, policy)
            groups.append(raw)
            summary[name][regime] = {risk: summarize(stats) for risk, stats in raw.items()}
            for risk, stats in raw.items():
                for method, data in stats.items():
                    rows.extend(attach_rows(
                        {"split": name, "regime": regime, "risk": risk, "method": method},
                        batch.block_id, data,
                    ))
            print(name, regime, "evaluated", flush=True)
        summary[name]["balanced"] = {}
        for risk in RISK_LEVELS:
            risk = str(risk)
            pooled = {
                m: {key: np.concatenate([g[risk][m][key] for g in groups])
                    for key in groups[0][risk][m]}
                for m in METHODS
            }
            summary[name]["balanced"][risk] = summarize(pooled)
    dump(args.out / "short_window.json", summary)
    save_rows(args.out / "short_window.csv", rows)


def rollout_selector(fit, cal, classifier, policy, name):
    def run(batch):
        forecast = planners.predictions(batch, fit, (name,))
        likelihoods = (
            probabilities(classifier, batch, forecast.nominal, fit.menu)
            if name == "outcome" else None
        )
        return decisions(fit, cal, forecast, likelihoods, policy, "0.02", name)[0]
    return run


def closed_and_runtime(args, fit, cal, classifier, policy):
    names = ("joint", "marginal_tuned", "scenario_rank", "outcome")
    selectors = {m: rollout_selector(fit, cal, classifier, policy, m) for m in names}
    report, endpoints, trajectories = {}, [], []
    for i, regime in enumerate(REGIMES):
        batch = model.make_batch(890081 + i * 31, args.missions, regime, mission=True)
        group, final = {}, {}
        for name in names:
            group[name], steps, final[name] = mission(
                batch, fit, cal, None, regime, 891091 + i, name,
                selector=selectors[name],
            )
            endpoints.extend(attach_rows({"regime": regime, "method": name},
                                         batch.block_id, final[name]))
            trajectories.extend(steps)
        group["outcome_paired_vs"] = {
            m: difference_joint(final["outcome"], result, 8044 + i)
            for m, result in final.items() if m != "outcome"
        }
        report[regime] = group
        print("Closed-loop", regime, "complete", flush=True)
    dump(args.out / "closed_loop.json", report)
    save_rows(args.out / "closed_loop_endpoints.csv", endpoints)
    save_rows(args.out / "closed_loop_trajectories.csv", trajectories)
    fixture = model.make_batch(903151, 52)
    times = {m: [] for m in names}
    for i in range(len(fixture.state)):
        local = fixture.take(slice(i, i + 1))
        # Round-robin timing uses the same inputs and both CPU implementations.
        for m in names[i % len(names):] + names[:i % len(names)]:
            t0 = perf_counter_ns()
            selectors[m](local)
            if i >= 4:
                times[m].append((perf_counter_ns() - t0) / 1e6)
    dump(args.out / "runtime.json", {
        m: {"n": len(ms), "median_ms": np.median(ms), "p95_ms": np.quantile(ms, .95),
            "samples_ms": ms} for m, ms in times.items()
    })


def replay(args, fit, cal, classifier, policy):
    report = {}
    for lead in (6, 12):
        batch = weather_replay.observed_background(args.weather, lead)
        raw = evaluate_batch(batch, fit, cal, classifier, policy)
        report[str(lead)] = {risk: {m: stats_dict(x) for m, x in group.items()}
                             for risk, group in raw.items()}
    dump(args.out / "archived_weather_replay.json", report)


def prefix_physics_margins(fit):
    batch = mix(906007, 600)
    rng = np.random.default_rng(906019)
    n = len(batch.state)
    batch.state[:, model.X] = rng.uniform(0, 50000, n)
    batch.state[:, model.Z] = rng.uniform(8550, 11880, n)
    batch.state[:, model.SOC] = model.BATTERY_FLOOR_WH + rng.uniform(50, 2500, n)
    batch.state[:, model.VYA] = np.clip(-batch.prior[:, model.WY] + rng.normal(0, 1, n),
                                      -9.5, 9.5)
    latency = np.repeat([55 if regime == model.DELAY else 5 for regime in REGIMES], 600)
    batch = model.assimilate(batch, rng, latency)
    pred = model.rollout(batch, fit.menu, fit.checks, fit.duration, stop_after=1)
    ref = model.rollout(batch, fit.menu, fit.checks, fit.duration, reference=True,
                        stop_after=1)
    return np.stack((pred.minimum_power_margin - ref.minimum_power_margin,
                     pred.minimum_airspeed_margin - ref.minimum_airspeed_margin),
                    axis=-1)


def guarded_selector(fit, classifier, settings, offset):
    def run(batch):
        nominal = model.rollout(batch, fit.menu, fit.checks, fit.duration)
        prob = probabilities(classifier, batch, nominal, fit.menu)
        prefix = model.rollout(batch, fit.menu, fit.checks, fit.duration, stop_after=1)
        eligible = nominal.preflight_ok & (prob[1] <= settings["limit"])
        eligible &= prefix.minimum_power_margin >= offset[:, 0]
        eligible &= prefix.minimum_airspeed_margin >= offset[:, 1]
        return selection(nominal, prob, settings, allowed=eligible)[0]
    return run


def guard_study(args, fit, cal, classifier, policy):
    errors = prefix_physics_margins(fit)
    nominal_labels = ("joint", "marginal_tuned", "scenario_rank", "outcome")
    selectors = {
        name: rollout_selector(fit, cal, classifier, policy, name)
        for name in nominal_labels
    }
    guards = {
        level: np.maximum(0., np.quantile(errors, level, axis=0))
        for level in (.80, .90, .95, .98)
    }
    options = {"outcome": selectors["outcome"]}
    options.update({
        str(level): guarded_selector(fit, classifier, policy["outcome"]["0.02"], buffer)
        for level, buffer in guards.items()
    })
    development = {}
    for tag, solver in options.items():
        counts = np.zeros(3, dtype=int)
        for i, regime in enumerate(REGIMES):
            sample = model.make_batch(907111 + i * 31, 48, regime, mission=True)
            _, _, endpoints = mission(
                sample, fit, cal, None, regime, 907999 + i, tag, selector=solver,
            )
            counts += [endpoints[key].sum() for key in
                       ("valid", "violation", "physical_violation")]
        development[tag] = counts.tolist()
        print("Prefix guard development", tag, counts.tolist(), flush=True)
    control = development["outcome"]
    candidates = [k for k in development if k != "outcome" and
                  development[k][1] <= control[1] + 1 and development[k][2] < control[2]]
    eligible = any(development[k][0] >= control[0] for k in candidates)
    if not candidates:
        record = {"status": "no_guard_improvement_on_development", "development": development}
        dump(args.out / "guard_frozen.json", record)
        return
    best = max(candidates, key=lambda k: (development[k][0], -development[k][2],
                                          -development[k][1]))
    selected_buffer = guards[float(best)]
    dump(args.out / "guard_frozen.json", {
        "confidence": float(best), "margin_buffer_candidate_w_and_mps": selected_buffer,
        "calibration_seed": 906007, "development_seed": 907111,
        "test_seed": 914081, "n_per_regime": args.missions,
        "development_preserved_completed_count": eligible,
        "development": development, "label_order": ["completed", "envelope_violation",
                                                    "physical_violation"],
    })
    selectors["guarded_outcome"] = options[best]
    report, raw = {}, []
    for i, regime in enumerate(REGIMES):
        test = model.make_batch(914081 + i * 31, args.missions, regime, mission=True)
        stats, ends = {}, {}
        for tag, solver in selectors.items():
            stats[tag], _, ends[tag] = mission(
                test, fit, cal, None, regime, 913991 + i, tag, selector=solver,
            )
            raw.extend(attach_rows({"regime": regime, "method": tag}, test.block_id, ends[tag]))
        stats["guarded_paired_vs"] = {
            tag: difference_joint(ends["guarded_outcome"], values, 9181 + i)
            for tag, values in ends.items() if tag != "guarded_outcome"
        }
        report[regime] = stats
        print("Prefix guard held-out", regime, "complete", flush=True)
    dump(args.out / "guard_test.json", report)
    save_rows(args.out / "guard_test_endpoints.csv", raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("develop", "test", "closed", "replay", "guard"),
                        required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--train-per-regime", type=int, default=2400)
    parser.add_argument("--cal-per-regime", type=int, default=850)
    parser.add_argument("--dev-per-regime", type=int, default=1200)
    parser.add_argument("--missions", type=int, default=120)
    parser.add_argument("--weather", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "develop":
        develop(args)
        return
    fitted = joblib.load(args.out / "fit.joblib")
    if args.stage == "test":
        score_test(args, *fitted)
    elif args.stage == "closed":
        closed_and_runtime(args, *fitted)
    elif args.stage == "guard":
        guard_study(args, *fitted)
    else:
        if args.weather is None:
            parser.error("--weather is required for replay")
        replay(args, *fitted)


if __name__ == "__main__":
    main()
