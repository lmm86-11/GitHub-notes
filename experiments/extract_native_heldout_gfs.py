"""Extract nearest-grid winds and heights from dated native NOAA GFS messages."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
from math import atan2, degrees, hypot
from pathlib import Path
from threading import Lock
from urllib.request import ProxyHandler, Request, build_opener

import eccodes


AWS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
FIELDS = {"HGT": "gh", "UGRD": "u", "VGRD": "v"}
LEVELS = (300, 250, 200)
DECODER = Lock()  # The Windows ecCodes wheel shares its definition parser across threads.


def fetch(url, byte_range=None):
    opener = build_opener(ProxyHandler({}))
    request = Request(url, headers={"Range": byte_range} if byte_range else {})
    with opener.open(request, timeout=24) as response:
        if byte_range and (response.status != 206 or not response.headers["Content-Range"].startswith(
                byte_range.replace("=", " ") + "/")):
            raise ValueError("Unexpected NOAA Content-Range")
        modified = parsedate_to_datetime(response.headers["Last-Modified"]).astimezone(timezone.utc)
        return response.read(), modified


def cycle(day, lead, stations, output):
    valid = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    init = valid - timedelta(hours=lead)
    tag = f"gfs.t{init:%H}z.pgrb2.0p25.f{lead:03d}"
    url = f"{AWS}/gfs.{init:%Y%m%d}/{init:%H}/atmos/{tag}"
    raw = output / "grib" / f"{day}_{lead:02d}"
    raw.mkdir(parents=True, exist_ok=True)
    inventory, available = fetch(url + ".idx")
    (raw / "inventory.idx").write_bytes(inventory)
    records = [line.split(":") for line in inventory.decode("ascii").splitlines()]
    fields = {site: {} for site in stations}
    grid = {}
    messages = []
    for i, row in enumerate(records[:-1]):
        name, pressure = row[3:5]
        if name not in FIELDS or pressure not in {f"{p} mb" for p in LEVELS}:
            continue
        level = int(pressure.split()[0])
        first, last = int(row[1]), int(records[i + 1][1]) - 1
        bounds = f"bytes={first}-{last}"
        content, modified = fetch(url, bounds)
        available = max(available, modified)
        filename = raw / f"{name}_{level}.grib2"
        filename.write_bytes(content)
        messages.append({"field": name, "level": level, "range": bounds,
                         "modified_utc": modified.isoformat(), "sha256": hashlib.sha256(content).hexdigest()})
        with DECODER:
            handle = eccodes.codes_new_from_message(content)
            try:
                expected = {"shortName": FIELDS[name], "typeOfLevel": "isobaricInhPa", "level": level,
                            "forecastTime": lead, "dataDate": int(init.strftime("%Y%m%d")),
                            "dataTime": init.hour * 100, "validityDate": int(valid.strftime("%Y%m%d")),
                            "validityTime": 0}
                if any(eccodes.codes_get(handle, key) != value for key, value in expected.items()):
                    raise ValueError(f"Unexpected encoded metadata for {name}/{level}")
                for site, (lat, lon) in stations.items():
                    point, = eccodes.codes_grib_find_nearest(handle, lat, lon)
                    node = (point["lat"], point["lon"])
                    if grid.setdefault(site, node) != node:
                        raise ValueError("GRIB fields disagree on the closest grid node")
                    fields[site][name, level] = point["value"]
            finally:
                eccodes.codes_release(handle)
    for site, reported in fields.items():
        hourly = {"time": [valid.strftime("%Y-%m-%dT%H:%M")]}
        for level in LEVELS:
            u, v = (reported[key, level] for key in ("UGRD", "VGRD"))
            hourly[f"wind_speed_{level}hPa"] = [hypot(u, v)]
            hourly[f"wind_direction_{level}hPa"] = [degrees(atan2(-u, -v)) % 360]
            hourly[f"geopotential_height_{level}hPa"] = [reported["HGT", level]]
        lat, lon = grid[site]
        record = {"data": {"latitude": lat, "longitude": lon, "hourly": hourly}, "forecast_url": url,
                  "source_index": url + ".idx", "available_utc": available.isoformat(),
                  "initialization_utc": init.isoformat(), "valid_utc": valid.isoformat(),
                  "hour_index": 0, "messages": messages}
        (output / f"{site}_{day}_00z_{lead}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def main(schedule, output, workers, limit):
    cohort = json.loads(schedule.read_text(encoding="utf-8"))
    output.mkdir(exist_ok=True, parents=True)
    jobs = [(day, lead) for day in cohort["dates"] for lead in cohort["leads_h"]]
    exclusions = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(day, lead, pool.submit(cycle, day, lead, cohort["stations"], output))
                   for day, lead in jobs[:limit]]
        for day, lead, task in futures:
            try:
                task.result()
                print(day, lead, "extracted", flush=True)
            except (ValueError, OSError, KeyError, eccodes.GribInternalError) as exc:
                exclusions.append({"date": day, "lead_h": lead, "reason": str(exc)})
                print(day, lead, str(exc), flush=True)
    (output / "extraction.json").write_text(json.dumps({"jobs": len(futures), "failed": exclusions}, indent=2),
                                             encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int)
    arguments = parser.parse_args()
    main(arguments.schedule, arguments.out, arguments.workers, arguments.limit)
