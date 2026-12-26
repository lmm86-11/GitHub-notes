"""Controlled fallback study of temporal correlation in battery reserve error."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm


RMS_W = 170.0
PERIOD_S = 120.0
LENGTHS = (3, 9, 18)
COEFFICIENTS = (0., .55, .85)
CONFIDENCE = .95


def stationary_ar(seed, count, coefficient, horizon):
    rng = np.random.default_rng(seed)
    samples = rng.normal(0, RMS_W, (count, horizon))
    innovations = np.sqrt(1 - coefficient**2) * samples[:, 1:].copy()
    for k in range(1, horizon):
        samples[:, k] = coefficient * samples[:, k - 1] + innovations[:, k - 1]
    return samples


def cumulative_std(horizon, sigma, rho):
    lag = np.arange(1, horizon)
    variance = horizon + 2 * np.sum((horizon - lag) * rho**lag)
    return sigma * np.sqrt(variance) * PERIOD_S / 3600


def assess(seed, train, n_test, coefficient, horizon):
    learned = stationary_ar(seed, train, coefficient, horizon)
    calibration = stationary_ar(seed + 1, train, coefficient, horizon)
    test = stationary_ar(seed + 2, n_test, coefficient, horizon)
    candidate_room = np.random.default_rng(seed + 3).uniform(0, 160, n_test)
    rho_hat = np.sum(learned[:, :-1] * learned[:, 1:]) / np.sum(learned[:, :-1]**2)
    rho_hat = float(np.clip(rho_hat, -.98, .98))
    sigma = float(np.sqrt(np.mean(learned**2)))
    calibration_energy = calibration.sum(axis=1) * PERIOD_S / 3600
    actual = test.sum(axis=1) * PERIOD_S / 3600
    rank = int(np.ceil((train + 1) * CONFIDENCE))
    stronger = float(np.partition(calibration_energy, rank - 1)[rank - 1])
    q = norm.ppf(CONFIDENCE)
    reserves = {
        "independent": q * cumulative_std(horizon, sigma, 0),
        "ar1": q * cumulative_std(horizon, sigma, rho_hat),
        "empirical_cumulative": stronger,
    }
    summary, rows = {}, []
    for method, reserve in reserves.items():
        choice = candidate_room >= reserve
        exceeds = actual > reserve
        violation = choice & (actual > candidate_room)
        valid = choice & ~violation
        summary[method] = {
            "reserve_wh": float(reserve),
            "exceeds_reserve_rate": float(exceeds.mean()),
            "valid_dispatch_rate": float(valid.mean()),
            "dispatch_violation_rate": float(violation.mean()),
        }
        rows.extend({
            "horizon": horizon, "rho": coefficient, "block": i, "method": method,
            "actual_error_wh": float(actual[i]), "available_buffer_wh": float(candidate_room[i]),
            "predicted_reserve_wh": float(reserve), "reserved_exceedance": bool(exceeds[i]),
            "selected": bool(choice[i]), "selected_violation": bool(violation[i]),
        } for i in range(n_test))
    return {"single_step_empirical_rms_w": float(np.sqrt(np.mean(test**2))),
            "single_step_population_rms_w": RMS_W, "fit_coefficient": rho_hat,
            "true_sigma_cumulative_wh": float(cumulative_std(horizon, RMS_W, coefficient)),
            "methods": summary}, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=617390)
    parser.add_argument("--cal", type=int, default=1800)
    parser.add_argument("--test", type=int, default=1200)
    args = parser.parse_args()
    if args.cal < 25 or args.test <= 0:
        parser.error("use at least 25 calibration blocks and a nonempty test")
    args.out.mkdir(exist_ok=True, parents=True)
    assert abs(cumulative_std(9, RMS_W, 0) - 3 * RMS_W * PERIOD_S / 3600) < 1e-12
    assert cumulative_std(18, RMS_W, .85) > cumulative_std(18, RMS_W, .55)
    report, raw = {}, []
    for i, coefficient in enumerate(COEFFICIENTS):
        for j, horizon in enumerate(LENGTHS):
            name = f"rho{coefficient}_steps{horizon}"
            report[name], rows = assess(args.seed + i * 100 + j * 7,
                                        args.cal, args.test, coefficient, horizon)
            raw.extend(rows)
    summary = {"model": "stationary controlled power-error paths", "fit_and_cal_each": args.cal,
               "test_per_cell": args.test, "base_seed": args.seed, "results": report}
    (args.out / "backup_energy_reserve.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                         encoding="utf-8")
    with (args.out / "backup_energy_reserve_windows.csv").open("w", encoding="utf-8",
                                                              newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw[0]))
        writer.writeheader()
        writer.writerows(raw)
    print("Controlled temporal correlation study completed.")


if __name__ == "__main__":
    main()
