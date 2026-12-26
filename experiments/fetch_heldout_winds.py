"""Archive independent-station horizontal-wind replay inputs with delivery witnesses."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, timedelta
import json
from pathlib import Path

import weather_replay as archive
from run_climb import dump


STATIONS = {
    "CHM00056187": (30.7500, 103.8667),
    "CHM00057494": (30.6000, 114.0500),
    "CHM00057687": (28.1167, 112.7833),
}
START = date(2026, 8, 4)
END = date(2026, 11, 24)
STRIDE_DAYS = 4


def fetch(out, native_only=False):
    cache = out / "source"
    cache.mkdir(parents=True, exist_ok=True)
    dates = {(START + timedelta(days=i)).isoformat()
             for i in range(0, (END - START).days + 1, STRIDE_DAYS)}
    items = []
    missing = []
    for site, (lat, lon) in STATIONS.items():
        profiles = archive.soundings(site, START.year, cache, dates)
        items.extend((day, site, lat, lon, release, obs, lead)
                     for day, (release, obs) in sorted(profiles.items()) for lead in (6, 12))
        missing.extend(dict(date=day, site=site, lead_h=lead, reason="IGRA profile or required levels unavailable")
                       for day in sorted(dates - profiles.keys()) for lead in (6, 12))
        print(f"{site}: {len(profiles)} soundings in the fixed date grid", flush=True)
    if native_only:
        original = archive.forecast

        def cached_native(station, day, lat, lon, lead, release, directory):
            path = directory / f"{station}_{day}_00z_{lead}.json"
            if not path.exists():
                raise ValueError("native GFS forecast unavailable")
            record = json.loads(path.read_text(encoding="utf-8"))
            if "messages" not in record:
                raise ValueError("not a native GRIB extraction")
            return original(station, day, lat, lon, lead, release, directory)

        archive.forecast = cached_native
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda item: archive.pair_case(item, cache), items))
    rows = [row for group, _ in results for row in group]
    dump(out / "weather_sources.json", {
        "station_catalog": "https://www.ncei.noaa.gov/pub/data/igra/igra2-station-list.txt",
        "sources": archive.OFFICIAL, "stations": STATIONS, "dates": sorted(dates), "leads_h": [6, 12],
        "forecast_delivery": "native NOAA GRIB" if native_only else "Open-Meteo Single Runs",
        "scheduled_profiles": len(dates) * len(STATIONS) * 2,
        "requests": len(items), "available_profiles": len(rows)//len(archive.LEVELS),
        "exclusions": missing + [dict(date=t[0], site=t[1], lead_h=t[-1], reason=error)
                       for t, (group, error) in zip(items, results) if not group],
    })
    if not rows:
        raise RuntimeError("No independent observed-wind profiles passed alignment checks")
    with (out / "matched_profiles.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows)//len(archive.LEVELS), "station-date-lead profiles matched.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    fetch(args.out, args.native_only)
