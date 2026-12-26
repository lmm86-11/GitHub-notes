"""Run the frozen climb benchmark and preserve paired decision evidence."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns
import tracemalloc

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.stats import beta

import climb_model as model
import climb_planners as planners
import weather_replay


REGIMES = (model.ORDINARY, model.FRONT, model.DELAY, model.GUST)
CORE_METHODS = ("nominal", "marginal_tuned", "scenario", "joint")


def dump(path, value):
    def convert(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(type(obj).__name__)
    path.write_text(json.dumps(value, indent=2, default=convert, allow_nan=False) + "\n",
                    encoding="utf-8")


def save_rows(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def stats_dict(data):
    executed = int(np.count_nonzero(data["dispatch"]))
    total = len(data["choice"])
    adverse = int(np.count_nonzero(data["violation"]))
    coverage = data["family_coverage"]
    margin = data["battery_floor_margin_wh"]
    track = data["peak_cross_track_m"]
    finite = np.isfinite(margin)
    return {
        "count": total,
        "valid_rate": float(data["valid"].mean()),
        "dispatch_rate": executed / total,
        "window_violation_rate": adverse / total,
        "grid_violation_rate": float(data["grid_violation"].mean()),
        "violation_given_dispatch": ratio(adverse, executed),
        "weather_family_coverage": float(coverage.mean()) if coverage.min() >= 0 else None,
        "physical_violation_rate": float(data["physical_violation"].mean()),
        "task_failure_rate": float(data["task_failure"].mean()),
        "retention_rate": ratio(data["retained_candidate_count"].sum(),
                                data["oracle_candidate_count"].sum()),
        "oracle_feasible_rate": float(data["oracle_feasible"].mean()),
        "missed_feasible_rate": float(data["missed"].mean()),
        "battery_margin_p05_wh": float(np.quantile(margin[finite], .05)) if finite.any() else None,
        "track_deviation_p95_m": float(np.quantile(track[finite], .95)) if finite.any() else None,
        "track_violation_max_m": float(data["cross_track_violation_m"][finite].max()) if finite.any() else None,
    }


def difference_joint(candidate, baseline, seed):
    diff = candidate["valid"].astype(int) - baseline["valid"].astype(int)
    a, b = candidate["violation"], baseline["violation"]
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    n = len(a)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, (999, n))
    ci = np.quantile(diff[draws].mean(axis=1), [.025, .975])
    upper_a = 1.0 if only_a == n else beta.ppf(.975, only_a + 1, n - only_a)
    lower_b = 0.0 if only_b == 0 else beta.ppf(.025, only_b, n - only_b + 1)
    return {"valid_delta": float(diff.mean()), "valid_ci95": ci.tolist(),
            "risk_delta": float((only_a - only_b) / n), "only_joint_bad": only_a,
            "only_baseline_bad": only_b, "risk_delta_upper95": float(upper_a - lower_b)}


def attach_rows(prefix, block_id, data):
    for i, block in enumerate(block_id):
        row = dict(prefix, block=str(block))
        for key, values in data.items():
            value = values[i].item()
            row[key] = value if not isinstance(value, float) or np.isfinite(value) else None
        yield row


def fit_splits(args, candidates, checks, seconds, seed, methods):
    fit = planners.fit_model(model.make_batch(seed, args.fit), model.candidate_menu(candidates),
                             checks, seconds, args.scenarios, seed + 15)
    tune_cal = planners.calibrate(model.make_batch(seed + 1, args.cal), fit)
    development = model.make_batch(seed + 2, args.dev)
    predicted = planners.predictions(development, fit, methods)
    reference = model.rollout(development, fit.menu, checks, seconds, reference=True)
    settings = planners.choose_on_development(fit, tune_cal, predicted, reference,
                                              methods, planners.RISK,
                                              planners.DEVELOPMENT_COVERAGE)
    calibration = planners.calibrate(model.make_batch(seed + 3, args.cal), fit)
    return fit, calibration, settings


def window_eval(batch, fit, calibration, settings, methods, mode="full",
                comparison=True, coverage_grid=False):
    batch = model.alternative_sensing(batch, mode)
    pred = planners.predictions(batch, fit, methods)
    ref = model.rollout(batch, fit.menu, fit.checks, fit.duration, reference=True)
    result = {}
    raw = {}
    for risk in planners.RISK:
        tag = str(risk)
        values = {
            m: planners.outcomes(*planners.choose(fit, calibration, pred, settings[m][tag]), ref)
            for m in methods
        }
        result[tag] = {m: stats_dict(v) for m, v in values.items()}
        raw[tag] = values
        if comparison and "joint" in values:
            result[tag]["paired_vs"] = {
                m: difference_joint(values["joint"], values[m], 736)
                for m in planners.MAIN_METHODS if m != "joint" and m in values
            }
    if coverage_grid:
        result["nominal_coverage_grid"] = {
            str(level): {
                m: stats_dict(planners.outcomes(
                    *planners.choose(fit, calibration, pred,
                                     planners.initial_config(m, confidence=level)), ref
                )) for m in ("weather_box", "weather_ellipsoid", "marginal", "joint")
            } for level in planners.COVERAGE
        }
    return result, raw


def sanity(args):
    out = args.out
    assert abs(float(model.standard_density(0)) - 1.225) < 0.003
    assert 0.40 < float(model.standard_density(10000)) < 0.43
    assert abs(float(model.charge_step(1200, 0, 90, 3600)) - 1100) < 1e-8
    assert abs(float(model.charge_step(1200, 100, 0, 3600)) - 1292) < 1e-8
    assert float(model.charge_step(4400, 800, 0, 3600)) == 4400
    assert np.isinf(planners.empirical_quantile(np.arange(120), .99667))
    assert planners.empirical_quantile(np.arange(299), 1 - 0.01 / 3) == 298
    test = model.make_batch(1210, 48)
    menu = model.candidate_menu(9)
    zero = test.forecast.copy()
    zero[:, :12] = 0
    wind = zero.copy()
    wind[:, 0] = 5
    quiescent = model.Batch(test.weather, zero, zero, test.aircraft, test.state,
                            test.half_width, test.time_s, test.block_id)
    r0 = model.rollout(quiescent, menu, 3, 360, weather=zero)
    r1 = model.rollout(quiescent, menu, 3, 360, weather=wind)
    assert np.allclose(r1.end[..., model.X] - r0.end[..., model.X], 1800)
    assert np.allclose(r1.minimum_airspeed_margin, r0.minimum_airspeed_margin)
    fit = planners.fit_model(test, menu, 3, 360, 8, 551)
    assert fit.scale.shape == (9, 3, 3)
    direct = model.rollout(test, menu, 3, 360, reference=True)
    assert np.all(direct.energy_min <= direct.end[..., model.SOC] + 1e-7)
    assert np.all(direct.peak_deviation + 1e-7 >= np.abs(direct.end[..., model.Y]))
    def sensitivity(controls):
        base = model.rollout(test, controls, 3, 360).margins
        signatures = []
        for k, delta in enumerate((2.0, 2.0, .18, .15)):
            perturb = test.forecast.copy()
            perturb[:, k] += delta
            change = model.rollout(test, controls, 3, 360, weather=perturb).margins - base
            centered = change - change.mean(axis=1, keepdims=True)
            signatures.append((centered / np.array([10, 20, 20])).ravel())
        return np.linalg.svd(np.asarray(signatures), compute_uv=False)

    sv = sensitivity(menu)
    assert sv[1] / sv[0] > .03
    assert sensitivity(np.repeat(menu[:1], 9, axis=0))[0] < 1e-8
    change_gust = test.weather.copy()
    change_gust[:, 12] *= 5
    storm = model.rollout(test, menu, 3, 360, weather=change_gust, reference=True)
    assert np.max(np.abs(storm.minimum_airspeed_margin - direct.minimum_airspeed_margin)) > .1
    alpha = np.linspace(14., 34., 61)
    rows = []
    for height in (0, 8000, 10000, 12000, 16000, 18000, 20000):
        for v in alpha:
            electrical, stall, available = model.flight_power(
                height, np.asarray(v), 1.0, 0.0, np.ones(4)
            )
            rows.append({"height_m": height, "tas_mps": v, "propulsion_w": electrical,
                         "motor_limit_w": available, "stall_margin_mps": v - 1.15 * stall,
                         "feasible_no_sun": bool(v >= 1.15 * stall and
                                                 electrical <= available and
                                                 electrical + model.BASE_HOTEL_W <= model.DISCHARGE_LIMIT_W)})
    save_rows(out / "E0_envelope.csv", rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.9))
    for altitude in (8000, 10000, 12000, 18000, 20000):
        q = [r for r in rows if r["height_m"] == altitude]
        v = np.array([r["tas_mps"] for r in q])
        y = np.array([r["propulsion_w"] for r in q]) / 1000
        line, = ax.plot(v, y, linewidth=1.0, label=f"{altitude / 1000:g} km")
        feasible = np.array([r["feasible_no_sun"] for r in q])
        ax.plot(v[feasible], y[feasible], linewidth=2.1, color=line.get_color())
    ax.axhline((model.DISCHARGE_LIMIT_W - model.BASE_HOTEL_W) / 1000,
               linestyle="--", color="grey", linewidth=1, label="battery limit, no sun")
    ax.set(xlabel="True airspeed (m/s)", ylabel="Propulsion electric power (kW)",
           title="Reference 1 m/s climb at zero bank")
    fig.text(.5, .015, "Thick segments satisfy the modelled power and airspeed limits.",
             ha="center", fontsize=8)
    ax.legend(ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .035, 1, 1))
    fig.savefig(out / "E0_envelope.png", dpi=170)
    plt.close(fig)
    dump(out / "E0_sanity.json", {"status": "PASS", "checks": 15,
          "relative_candidate_sensitivity_singular_values": (sv / sv[0]).tolist(),
          "numeric_envelope_rows": len(rows), "python": platform.python_version(),
          "numpy": np.__version__})


def scenario_grid(args):
    core_resolution = (9, 3)
    primary = []
    for repeat in range(args.repeats):
        primary.append((9, 3, 360, repeat, True))
    secondary = [(n, t, 360, 0, False) for n in (5, 9, 15) for t in (1, 3, 6)
                 if (n, t) != core_resolution]
    return primary + secondary


def synthetic(args):
    out = args.out
    for n, t, seconds, repeat, primary in scenario_grid(args):
        label = f"E1_a{n}_t{t}_r{repeat}"
        methods = planners.METHODS if primary else CORE_METHODS
        seed = args.seed + repeat * 1000 + 20 * n + t
        fit, cal, settings = fit_splits(args, n, t, seconds, seed, methods)
        # Write frozen development-selected settings before opening any test batch.
        dump(out / (label + "_frozen.json"), {"fit_seed": seed, "settings": settings,
             "scale": fit.scale, "scenarios": fit.scenario_idx, "fit": args.fit,
             "calibration": args.cal, "development": args.dev})
        table, all_rows = {}, []
        for i, regime in enumerate(REGIMES):
            count = args.test if primary else args.sweep
            batch = model.make_batch(seed + 100 + i, count, regime)
            table[regime], raw = window_eval(
                batch, fit, cal, settings, methods, coverage_grid=primary
            )
            for risk, variants in raw.items():
                for name, data in variants.items():
                    pre = {"regime": regime, "risk_target": risk, "method": name}
                    all_rows.extend(attach_rows(pre, batch.block_id, data))
        dump(out / (label + ".json"), table)
        save_rows(out / (label + "_windows.csv"), all_rows)
        print(label + " done", flush=True)


def weather_stage(args, fit, cal, settings):
    path = args.weather / "matched_profiles.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    rows, summary = [], {}
    for lead in (6, 12):
        for station in weather_replay.STATIONS:
            for era in ("early", "late"):
                pname = f"{station}/{era}/{lead}h"
                try:
                    block = weather_replay.observed_background(path, lead, station, era)
                except ValueError as exc:
                    summary[pname] = {"missing": str(exc)}
                    continue
                summary[pname] = {}
                for sense in ("full", "prior", "wind", "light"):
                    result, raw = window_eval(block, fit, cal, settings, CORE_METHODS,
                                              mode=sense, comparison=False)
                    summary[pname][sense] = result
                    for name, data in raw["0.02"].items():
                        pre = {"subset": pname, "sensing": sense, "method": name}
                        rows.extend(attach_rows(pre, block.block_id, data))
    dump(args.out / "E2_public_weather.json", summary)
    save_rows(args.out / "E2_public_weather_windows.csv", rows)
    print("E2 paired weather done", flush=True)



def update_local_observation(batch, generator, delay_s):
    return model.assimilate(batch, generator, delay_s)


def mission(batch, fit, calibration, setting, regime, seed, variant, omit=None,
            selector=None):
    n = len(batch.state)
    state = batch.state.copy()
    clock = batch.time_s.copy()
    start_time = batch.time_s.copy()
    active = np.ones(n, dtype=bool)
    code = np.full(n, "timeout", dtype="U20")
    mission_risk = np.zeros(n, dtype=bool)
    flight_event = np.zeros(n, dtype=bool)
    no_backup = np.zeros(n, dtype=bool)
    battery = state[:, model.SOC].copy()
    peak = np.abs(state[:, model.Y])
    fallback_count = np.zeros(n, dtype=int)
    menu = fit.menu
    deadline = 85 * 60
    exit_progress_m = 50000.0
    initial_x = state[:, model.X].copy()
    advance = fit.duration / fit.checks
    delay = 55 if regime == model.DELAY else 5
    generator = np.random.default_rng(seed)
    steps = []
    # Advance all episode IDs to draw identical sensor errors across methods
    # even when some methods end an episode earlier.
    for k in range(int(np.ceil(deadline / advance))):
        if not active.any():
            break
        execution = min(advance, deadline - k * advance)
        data = model.Batch(batch.weather, batch.forecast, batch.prior, batch.aircraft,
                           state, batch.half_width, clock, batch.block_id)
        data = update_local_observation(data, generator, delay)
        ids = np.flatnonzero(active)
        local = data.take(ids)
        if selector is None:
            pred = planners.predictions(local, fit, (setting["method"],))
            selected, _, _ = planners.choose(fit, calibration, pred, setting, omit=omit)
        else:
            selected = selector(local)
        backup = selected < 0
        controls = menu[np.maximum(selected, 0)].copy()
        controls[backup] = [0.0, 19.0, 19.0, 0.0]
        executable = np.ones(len(ids), dtype=bool)
        if backup.any():
            bounds = model.rollout(local.take(backup), controls[backup, None, :],
                                   fit.checks, fit.duration, stop_after=1,
                                   execution_seconds=execution)
            executable[backup] = bounds.flight_ok[:, 0] & (bounds.segment_min[:, 0] >= 0).all(axis=1)
        unavailable = ids[~executable]
        no_backup[unavailable] = True
        active[unavailable] = False
        code[unavailable] = "no_backup"
        fallback_count[ids[backup & executable]] += 1
        flight_ids = ids[executable]
        if len(flight_ids):
            flown = model.rollout(local.take(executable), controls[executable, None, :],
                                  fit.checks, fit.duration, reference=True, stop_after=1,
                                  execution_seconds=execution)
            state[flight_ids] = flown.end[:, 0]
            clock[flight_ids] += execution
            battery[flight_ids] = np.minimum(battery[flight_ids], flown.energy_min[:, 0])
            peak[flight_ids] = np.maximum(peak[flight_ids], flown.peak_deviation[:, 0])
            bad = np.any(flown.segment_min[:, 0] < 0, axis=1)
            flight_bad = ~flown.flight_ok[:, 0]
            mission_risk[flight_ids] |= bad
            flight_event[flight_ids] |= flight_bad
            for m, idx in enumerate(flight_ids):
                if bad[m]:
                    code[idx] = "battery" if flown.segment_min[m, 0, 0] < 0 else "corridor"
                    active[idx] = False
                elif flight_bad[m]:
                    code[idx] = "physical_limit"
                    active[idx] = False
                elif state[idx, model.Z] >= 12000:
                    entered = (state[idx, model.X] - initial_x[idx] >= exit_progress_m and
                               abs(state[idx, model.Y]) <= .96 * batch.half_width[idx])
                    code[idx] = "success" if entered else "exit_missed"
                    active[idx] = False
        if k * advance + execution >= deadline:
            active[:] = False
        for i, idx in enumerate(ids):
            steps.append({
                "regime": regime, "variant": variant, "block": int(batch.block_id[idx]),
                "step": k, "choice": int(selected[i]), "executed": bool(executable[i]),
                "elapsed_s": clock[idx] - start_time[idx], "x_m": state[idx, model.X],
                "y_m": state[idx, model.Y], "altitude_m": state[idx, model.Z],
                "energy_wh": state[idx, model.SOC], "status": "active" if active[idx] else code[idx],
                "min_energy_wh": battery[idx], "peak_cross_track_m": peak[idx],
            })
    good = code == "success"
    summary = {
        "count": n, "success_rate": float(good.mean()),
        "deadline_s": deadline, "exit_progress_min_m": exit_progress_m,
        "any_battery_or_corridor_violation": float(mission_risk.mean()),
        "any_flight_limit_violation": float(flight_event.mean()),
        "no_backup_rate": float(no_backup.mean()),
        "fallback_rate": float((fallback_count > 0).mean()),
        "mean_fallback_count": float(fallback_count.mean()),
        "elapsed_success_min": float(np.mean(clock[good] - start_time[good]) / 60) if good.any() else None,
        "min_energy_margin_p05_wh": float(np.quantile(battery - model.BATTERY_FLOOR_WH, .05)),
        "cross_track_p95_m": float(np.quantile(peak, .95)),
        "final_status": {str(status): int((code == status).sum()) for status in np.unique(code)},
    }
    endpoint = {
        "valid": good, "violation": mission_risk, "physical_violation": flight_event,
        "reason": code, "elapsed_s": clock - start_time, "min_energy_wh": battery,
        "peak_cross_track_m": peak, "fallback_count": fallback_count,
    }
    return summary, steps, endpoint


def closed_loop(args, fit, cal, settings):
    examples, endpoints, summary = [], [], {}
    for i, regime in enumerate(REGIMES):
        block = model.make_batch(args.seed + 4000 + i, args.missions, regime, mission=True)
        summary[regime] = {}
        variants = [(m, settings[m]["0.02"], None) for m in (*CORE_METHODS, "sse_proxy")]
        if regime in (model.ORDINARY, model.FRONT):
            variants += [
                ("joint_no_energy", settings["joint"]["0.02"], [0]),
                ("joint_no_corridor", settings["joint"]["0.02"], [1, 2]),
            ]
        compare = {}
        for name, option, omit in variants:
            summary[regime][name], rows, endpoint = mission(
                block, fit, cal, option, regime, args.seed + 4505 + i, name, omit
            )
            examples.extend(rows)
            endpoints.extend(attach_rows({"regime": regime, "variant": name},
                                         block.block_id, endpoint))
            compare[name] = endpoint
        summary[regime]["joint_paired_vs"] = {
            name: difference_joint(compare["joint"], compare[name], args.seed + 789)
            for name in ("marginal_tuned", "scenario")
        }
        if regime == model.ORDINARY:
            for reserve_band in ("low_start", "high_start"):
                start = block.state.copy()
                adjust = -360 if reserve_band == "low_start" else 360
                start[:, model.SOC] = np.minimum(model.BATTERY_CAPACITY_WH,
                                                   start[:, model.SOC] + adjust)
                changed = model.Batch(block.weather, block.forecast, block.prior,
                                      block.aircraft, start, block.half_width,
                                      block.time_s, block.block_id)
                for name in ("joint", "scenario"):
                    label = name + "_" + reserve_band
                    summary[regime][label], rows, endpoint = mission(
                        changed, fit, cal, settings[name]["0.02"], regime,
                        args.seed + 4505 + i, label,
                    )
                    examples.extend(rows)
                    endpoints.extend(attach_rows({"regime": regime, "variant": label},
                                                 block.block_id, endpoint))
        print("E3 " + regime + " done", flush=True)
    for duration in (240, 480):
        otherfit, othercal, other = fit_splits(args, 9, 3, duration,
                                               args.seed + 6500 + duration, ("joint",))
        block = model.make_batch(args.seed + 4000, args.missions, model.ORDINARY, mission=True)
        label = f"joint_{duration}s"
        summary[model.ORDINARY][label], rows, endpoint = mission(
            block, otherfit, othercal, other["joint"]["0.02"], model.ORDINARY,
            args.seed + 4505, label,
        )
        examples.extend(rows)
        endpoints.extend(attach_rows({"regime": model.ORDINARY, "variant": label},
                                     block.block_id, endpoint))
    dump(args.out / "E3_closed_loop.json", summary)
    save_rows(args.out / "E3_trajectory_steps.csv", examples)
    save_rows(args.out / "E3_trajectory_endpoints.csv", endpoints)


def runtime(args, fit, cal, settings):
    batch = model.make_batch(args.seed + 9840, 18)
    summary, rows = {}, []
    for method in planners.METHODS:
        config = settings[method]["0.02"]
        generator = np.random.default_rng(7722)

        def one(index, rng):
            k = index % len(batch.state)
            obs = update_local_observation(batch.take(slice(k, k + 1)), rng, 5)
            pred = planners.predictions(obs, fit, (method,))
            choice, allowed, _ = planners.choose(fit, cal, pred, config)
            if choice[0] < 0:
                controls = np.array([[0, 19, 19, 0]])
                model.rollout(obs, controls, fit.checks, fit.duration, stop_after=1)
            return int(choice[0])

        for i in range(4):
            one(i, generator)
        measurements = []
        for i in range(args.repeats_runtime):
            t0 = perf_counter_ns()
            choice = one(i, generator)
            elapsed_ms = (perf_counter_ns() - t0) / 1e6
            measurements.append(elapsed_ms)
            rows.append({"method": method, "iteration": i, "latency_ms": elapsed_ms,
                         "choice": choice})
        tracemalloc.start()
        for i in range(3):
            one(i, generator)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        summary[method] = {
            "n": len(measurements),
            "median_ms": float(np.median(measurements)),
            "p95_ms": float(np.quantile(measurements, .95)),
            "p99_ms": float(np.quantile(measurements, .99)),
            "miss_over_100ms": float((np.array(measurements) > 100).mean()),
            "peak_traced_bytes": peak,
        }
    summary["host"] = {"platform": platform.platform(), "cpu": platform.processor(),
                       "python": platform.python_version(), "numpy": np.__version__,
                       "threads": 1, "memory_measure": "Python tracemalloc allocations"}
    dump(args.out / "E4_runtime.json", summary)
    save_rows(args.out / "E4_runtime_samples.csv", rows)
    print("E4 runtime done", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("sanity", "synthetic", "weather",
                                           "closed-loop", "runtime"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--weather", type=Path)
    parser.add_argument("--seed", type=int, default=280110)
    parser.add_argument("--fit", type=int, default=760)
    parser.add_argument("--cal", type=int, default=1800)
    parser.add_argument("--dev", type=int, default=700)
    parser.add_argument("--test", type=int, default=540)
    parser.add_argument("--sweep", type=int, default=260)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--scenarios", type=int, default=32)
    parser.add_argument("--missions", type=int, default=120)
    parser.add_argument("--repeats-runtime", type=int, default=72)
    args = parser.parse_args()
    if min(args.fit, args.cal, args.dev, args.test, args.sweep, args.repeats,
           args.scenarios, args.missions, args.repeats_runtime) <= 0:
        parser.error("sample counts must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / ("config_" + args.stage + ".json")
    dump(manifest, {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    if args.stage == "sanity":
        sanity(args)
    elif args.stage == "synthetic":
        synthetic(args)
    else:
        fit, cal, settings = fit_splits(args, 9, 3, 360, args.seed + 183, planners.METHODS)
        if args.stage == "weather":
            if args.weather is None:
                parser.error("--weather is required for weather replay")
            weather_stage(args, fit, cal, settings)
        elif args.stage == "closed-loop":
            closed_loop(args, fit, cal, settings)
        elif args.stage == "runtime":
            runtime(args, fit, cal, settings)


if __name__ == "__main__":
    main()
