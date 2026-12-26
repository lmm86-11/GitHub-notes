"""Fetch and pair dated GFS forecasts with NOAA IGRA radiosondes.

Only forecast fields are used as external planner inputs. Vertical wind,
shortwave and subgrid errors remain simulated, including the local sensors.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
import requests

from climb_model import Batch, make_batch, Y, Z, WX, WY


STATIONS = {
    "CHM00054511": (39.9333, 116.2833),
    "CHM00058362": (31.4167, 121.4500),
}
LEVELS = (300, 250, 200)
IGRA = "https://www.ncei.noaa.gov/pub/data/igra/data/data-y2d"
OPEN_METEO = "https://single-runs-api.open-meteo.com/v1/forecast"
NATIVE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
OFFICIAL = {
    "station_format": "https://www.ncei.noaa.gov/pub/data/igra/data/igra2-data-format.txt",
    "gfs_runs": "https://open-meteo.com/en/docs/single-runs-api",
    "gfs_source": "https://www.nco.ncep.noaa.gov/pmb/products/gfs/",
}


def response(url, params=None, head=False):
    for attempt in range(2):
        try:
            with requests.Session() as session:
                session.trust_env = bool(attempt)
                r = session.request("HEAD" if head else "GET", url, params=params,
                                    timeout=(8, 18))
                r.raise_for_status()
                return r
        except requests.RequestException:
            if attempt:
                raise


def elapsed_seconds(value):
    return value // 100 * 60 + value % 100


def soundings(station, year, cache, dates):
    path = cache / (station + "-" + str(year) + ".zip")
    if not path.exists():
        url = f"{IGRA}/{station}-data-beg{year}.txt.zip"
        data = response(url).content
        with zipfile.ZipFile(BytesIO(data)) as archive:
            assert archive.namelist(), "empty IGRA archive"
        path.write_bytes(data)
    out = {}
    with zipfile.ZipFile(path) as archive:
        f = archive.open(archive.namelist()[0])
        key = None
        for b in f:
            line = b.decode("ascii", "replace").rstrip("\n")
            if line.startswith("#"):
                key = None
                date = line[13:17] + "-" + line[18:20] + "-" + line[21:23]
                if date in dates and line[24:26] == "00":
                    release = line[27:31].strip()
                    if release.isdigit() and 0 <= int(release) < 2400:
                        key = date
                        out.setdefault(key, (release, {}))
                    else:
                        key = date
                        out.setdefault(key, (None, {}))
                continue
            if key is None or len(line) < 51 or line[0] != "1":
                continue
            try:
                level = int(line[9:15]) // 100
                height = int(line[16:21])
                elapsed = int(line[3:8])
                direction = int(line[40:45])
                speed = int(line[46:51]) / 10.0
            except ValueError:
                continue
            if level in LEVELS and height > 4000 and speed >= 0 and 0 <= direction <= 360:
                out[key][1].setdefault(level, (height, direction, speed, elapsed))
    return {k: v for k, v in out.items() if all(p in v[1] for p in LEVELS)}


def forecast(station, date, latitude, longitude, lead, actual_release, cache):
    valid = datetime.fromisoformat(date).replace(tzinfo=timezone.utc)
    init = valid - timedelta(hours=lead)
    init_hour = init.hour
    file = cache / f"{station}_{date}_00z_{lead}.json"
    if file.exists():
        cached = json.loads(file.read_text(encoding="utf-8"))
        if (cached["valid_utc"] == valid.isoformat() and
                cached["initialization_utc"] == init.isoformat()):
            return cached
    native_url = (f"{NATIVE}/gfs.{init:%Y%m%d}/{init_hour:02d}/atmos/"
                  f"gfs.t{init_hour:02d}z.pgrb2.0p25.f{lead:03d}.idx")
    source = response(native_url, head=True)
    available = parsedate_to_datetime(source.headers["Last-Modified"]).astimezone(timezone.utc)
    if available < init or available > actual_release:
        raise ValueError("NOAA delivery witness beyond the sounding release")
    variables = ",".join(f"{name}_{p}hPa" for p in LEVELS
                         for name in ("wind_speed", "wind_direction", "geopotential_height"))
    q = {
        "latitude": latitude, "longitude": longitude, "run": f"{init:%Y-%m-%dT%H}:00",
        "models": "ncep_gfs025", "hourly": variables, "wind_speed_unit": "ms",
        "forecast_hours": lead + 1, "timezone": "GMT",
    }
    r = response(OPEN_METEO, params=q)
    data = r.json()
    times = data["hourly"]["time"]
    index = times.index(valid.strftime("%Y-%m-%dT%H:%M"))
    for k in variables.split(","):
        if data["hourly"][k][index] is None:
            raise ValueError("incomplete aligned forecast")
    pair = {"data": data, "forecast_url": r.url, "source_index": native_url,
            "available_utc": available.isoformat(), "initialization_utc": init.isoformat(),
            "valid_utc": valid.isoformat(), "hour_index": index}
    file.write_text(json.dumps(pair, indent=2), encoding="utf-8")
    return pair


def pair_case(item, cache):
    date, site, lat, lon, release, obs, lead = item
    if release is None:
        return (), "missing measured release time"
    try:
        nominal = datetime.fromisoformat(date).replace(tzinfo=timezone.utc)
        reported = nominal.replace(
            hour=int(release[:2]), minute=int(release[2:]), tzinfo=timezone.utc
        )
        if reported - nominal > timedelta(hours=12):
            reported -= timedelta(days=1)
        data = forecast(site, date, lat, lon, lead, reported, cache)
        if datetime.fromisoformat(data["available_utc"]) > reported:
            return (), "cached forecast arrived after measured release"
        idx = data["hour_index"]
        hourly = data["data"]["hourly"]
        fields = []
        for level in LEVELS:
            h, direction, speed, elapsed = obs[level]
            if elapsed < 0 or elapsed % 100 >= 60:
                return (), "missing measured layer sampling time"
            layer_time = reported + timedelta(seconds=elapsed_seconds(elapsed))
            valid = datetime.fromisoformat(data["valid_utc"])
            time_delta_min = (layer_time - valid).total_seconds() / 60
            if abs(time_delta_min) > 60:
                return (), "IGRA observation differs from forecast valid time by over 60 min"
            fields.append({
                "date": date, "site": site, "lead_h": lead, "pressure_hpa": level,
                "obs_height_m": h, "obs_direction": direction, "obs_speed_mps": speed,
                "forecast_height_m": hourly[f"geopotential_height_{level}hPa"][idx],
                "forecast_direction": hourly[f"wind_direction_{level}hPa"][idx],
                "forecast_speed_mps": hourly[f"wind_speed_{level}hPa"][idx],
                "forecast_initialization_utc": data["initialization_utc"],
                "native_index_last_modified_utc": data["available_utc"],
                "forecast_valid_utc": data["valid_utc"],
                "sounding_release_utc": reported.isoformat(),
                "actual_layer_utc": layer_time.isoformat(),
                "layer_time_delta_min": time_delta_min,
                "native_index_url": data["source_index"], "forecast_url": data["forecast_url"],
                "forecast_grid_lat": data["data"]["latitude"],
                "forecast_grid_lon": data["data"]["longitude"],
            })
        return fields, None
    except (ValueError, KeyError, requests.RequestException) as exc:
        return (), str(exc)


def fetch(output, max_days):
    cache = output / "source"
    cache.mkdir(parents=True, exist_ok=True)
    start = datetime(2026, 4, 20)
    dates = {(start + timedelta(days=4 * i)).date().isoformat() for i in range(max_days)}
    dates.add("2026-06-01")
    tasks = []
    for site, (lat, lon) in STATIONS.items():
        for date, (release, obs) in sorted(soundings(site, 2026, cache, dates).items()):
            for lead in (6, 12):
                tasks.append((date, site, lat, lon, release, obs, lead))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda item: pair_case(item, cache), tasks))
    fields = [r for group, _ in results for r in group]
    omitted = [{"date": task[0], "site": task[1], "lead_h": task[-1], "why": error}
               for task, (group, error) in zip(tasks, results) if not group]
    metadata = {"official": OFFICIAL, "candidate_dates": sorted(dates),
                "usable_sounding_dates": len(tasks) // 2, "forecast_requests": len(tasks),
                "paired_profiles": len(fields) // len(LEVELS), "omitted": omitted}
    (output / "weather_sources.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if not fields:
        raise RuntimeError("No matched measured profiles; see weather_sources.json")
    with (output / "matched_profiles.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields[0]))
        writer.writeheader()
        writer.writerows(fields)
    return metadata


def wind_components(speed, direction):
    angle = np.deg2rad(direction)
    return -speed * np.sin(angle), -speed * np.cos(angle)


def observed_background(filepath, lead, region=None, era=None):
    with filepath.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    grouped = {}
    for row in rows:
        if int(row["lead_h"]) != lead:
            continue
        if region and region != row["site"]:
            continue
        is_late = row["date"] >= "2026-09-01"
        if era and is_late != (era == "late"):
            continue
        grouped.setdefault((row["date"], row["site"]), []).append(row)
    if not grouped:
        raise ValueError("no matched data in requested held-out group")
    seeds = {key: int(key[0].replace("-", "")) * 3 + list(STATIONS).index(key[1])
             for key in grouped}
    parts = []
    for key, levels in sorted(grouped.items()):
        native = make_batch(seeds[key], 1)
        weather = native.weather.copy()
        forecast_weather = native.prior.copy()
        weather[:, 6:8] *= 0.35
        forecast_weather[:, 6:8] = 0
        for name, coefficient in (("obs", weather), ("forecast", forecast_weather)):
            height = np.array([float(r[f"{name}_height_m"]) for r in levels])
            speed = np.array([float(r[f"{name}_speed_mps"]) for r in levels])
            direction = np.array([float(r[f"{name}_direction"]) for r in levels])
            uv = np.column_stack(wind_components(speed, direction))
            slope, intercept = np.polyfit((height - 9800) / 2200, uv, 1)
            coefficient[:, :2] = intercept
            coefficient[:, 4:6] = slope
        prior = forecast_weather.copy()
        rng = np.random.default_rng(seeds[key] + 777)
        # A local wind sensor is simulated at the starting altitude. The fitted
        # reference slope is deliberately not given to the planning update.
        h = np.clip(native.state[:, Z], 8500.0, 11300.0)
        native.state[:, Z] = h
        ratio = (h - 9800) / 2200
        local = weather[:, [WX, WY]] + ratio[:, None] * weather[:, 4:6]
        local += rng.normal(0, 2.0, (1, 2))
        error = local - (prior[:, :2] + ratio[:, None] * prior[:, 4:6])
        forecast_weather[:, :2] += 0.58 * error
        forecast_weather[:, 3] = native.forecast[:, 3]
        parts.append(Batch(weather, forecast_weather, prior, native.aircraft,
                           native.state, native.half_width, native.time_s,
                           np.array([key[0] + "/" + key[1]])))
    return Batch(*(np.concatenate([getattr(p, name) for p in parts])
                   for name in parts[0].__dataclass_fields__))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--days", type=int, default=54)
    args = p.parse_args()
    if not 1 <= args.days <= 54:
        p.error("--days must be between 1 and 54")
    result = fetch(args.out, args.days)
    print(json.dumps({k: v for k, v in result.items() if k not in ("omitted", "candidate_dates")},
                     indent=2))
