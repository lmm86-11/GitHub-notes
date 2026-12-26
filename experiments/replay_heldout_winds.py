"""Evaluate frozen short-window policies on independent IGRA/GFS backgrounds."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path

import numpy as np

import weather_replay as archive
from conditional_climb import M, METHODS, TrainingContext, evaluate
from fetch_heldout_winds import STATIONS
from risk_matched_climb import fingerprint
from run_climb import dump


FIT = 1014101
DRAW_OFFSET = 216071
FIELDS = ("choice", "effective", "event", "battery", "corridor", "flight", "terminal_failure", "oracle")


def validated_profiles(path):
    grouped = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            key = (r["date"], r["site"], int(r["lead_h"]))
            times = {name: datetime.fromisoformat(r[name]) for name in (
                "forecast_initialization_utc", "native_index_last_modified_utc", "forecast_valid_utc",
                "sounding_release_utc", "actual_layer_utc")}
            assert key[1] in STATIONS and key[2] in (6, 12)
            assert times["forecast_initialization_utc"] <= times["native_index_last_modified_utc"] <= times["sounding_release_utc"]
            assert times["actual_layer_utc"] >= times["sounding_release_utc"]
            assert (times["forecast_valid_utc"] - times["forecast_initialization_utc"]).total_seconds() == 3600 * key[2]
            alignment = (times["actual_layer_utc"] - times["forecast_valid_utc"]).total_seconds() / 60
            assert abs(alignment) <= 60 and abs(alignment - float(r["layer_time_delta_min"])) < 1e-8
            assert r["forecast_url"].startswith(archive.NATIVE) and r["native_index_url"] == r["forecast_url"] + ".idx"
            grouped[key].append(r)
    for levels in grouped.values():
        assert sorted(int(r["pressure_hpa"]) for r in levels) == sorted(archive.LEVELS)
    return grouped


def effect_by_date(records, labels, field, method):
    difference = records["outcome"][:, field] - records[method][:, field]
    _, blocks = np.unique([day for day, _ in labels], return_inverse=True)
    sizes = np.bincount(blocks)
    numerators = np.bincount(blocks, weights=difference)
    interval = None
    if len(sizes) >= 10 and np.any(difference):
        rng = np.random.default_rng(230529)
        ids = rng.integers(0, len(sizes), (19999, len(sizes)))
        draws = numerators[ids].sum(axis=1) / sizes[ids].sum(axis=1)
        interval = np.quantile(draws, [.025, .975]).tolist()
    return {"delta": difference.mean(), "discordance": np.count_nonzero(difference), "ci95": interval}


def run(path, previous, output):
    profiles = validated_profiles(path)
    archive.STATIONS = STATIONS
    policies = output / "short_policies.json"
    frozen = json.loads(policies.read_text(encoding="utf-8"))[str(FIT)]
    context = TrainingContext(FIT, previous)
    summary = {}
    decisions = []
    overlap = []
    for lead in (6, 12):
        labels = sorted((d, s) for d, s, l in profiles if l == lead)
        if not labels:
            continue
        overlap.append(set(labels))
        reference_inputs = archive.observed_background(path, lead)
        assert np.array_equal(reference_inputs.block_id, [f"{d}/{s}" for d, s in labels])
        block = replace(reference_inputs, block_id=np.arange(len(labels)))
        # Matched station-dates share all simulation draws and policy coins across forecast leads.
        lanes = np.array([np.random.default_rng(int(d.replace("-", "")) * len(STATIONS) + list(STATIONS).index(s) +
                                              DRAW_OFFSET).random(M + 1) for d, s in labels])
        records = evaluate(block, context, lanes[:, :M], lanes[:, M], frozen)
        for method in METHODS:
            for (day, site), row in zip(labels, records[method]):
                decisions.append({"date": day, "site": site, "lead_h": lead, "method": method,
                                  **dict(zip(FIELDS, row.tolist()))})
        layers = [r for day, site in labels for r in profiles[day, site, lead]]
        squared_errors = []
        for row in layers:
            measured, forecast = (archive.wind_components(float(row[f"{key}_speed_mps"]),
                                                          float(row[f"{key}_direction"]))
                                  for key in ("obs", "forecast"))
            squared_errors.append(np.square(np.subtract(measured, forecast)).sum())
        groups = {"all": np.arange(len(labels)), **{
            site: np.flatnonzero([s == site for _, s in labels]) for site in STATIONS}}
        summary[str(lead)] = {
            "n_station_dates": len(labels), "n_unique_dates": len({d for d, _ in labels}),
            "site_counts": dict(Counter(s for _, s in labels)), "wind_vector_rmse_mps": np.sqrt(np.mean(squared_errors)),
            "groups": {site: {m: {"n": len(idx), "dispatched": np.count_nonzero(records[m][idx, 0] >= 0),
                                    "effective": int(records[m][idx, 1].sum()), "event": int(records[m][idx, 2].sum())}
                              for m in METHODS} for site, idx in groups.items()},
            "paired_outcome_vs": {m: {"effective": effect_by_date(records, labels, 1, m),
                                      "event": effect_by_date(records, labels, 2, m)} for m in METHODS[1:]},
        }
    if not decisions:
        raise RuntimeError("No independent aligned profiles to replay")
    with (output / "external_decisions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    dump(output / "external_replay.json", {"fit_seed": FIT, "matched_profiles_sha256": fingerprint(path),
                                          "policy_sha256": fingerprint(policies), "lead_summary": summary,
                                          "shared_station_dates": len(set.intersection(*overlap)) if len(overlap) == 2 else 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.profiles, args.previous, args.out)
