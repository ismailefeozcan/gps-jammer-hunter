"""Stage 1, step 1: save one day of ADS-B points for one region as Parquet.

The daily adsb.lol archive is several GB. We stream it, keep only the points
inside the region (and time window), and never store the archive itself.
Aircraft are handled in small batches on several CPU cores.

Usage:
    python scripts/extract_region.py --date 2026-12-23
    python scripts/extract_region.py --date 2026-12-23 --start-hour 6 --end-hour 12

Data: adsb.lol, Open Database License (ODbL) 1.0.
"""
import argparse
import gzip
import json
import tarfile
import time
import urllib.error
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import pandas as pd

from check_nic_nacp import (DETAILS, LAT, LON, REGIONS, SOURCE, URL,
                            find_traces_offset, inside, open_range)

TIME_OFFSET, ALTITUDE = 0, 3
MAX_RETRIES = 8
BATCH_SIZE = 400  # aircraft sent to the worker processes at once
NORMAL_NIC = 7    # rules require NIC 7 or better in normal operation


class ArchiveReader:
    """Read the parts of a split archive as one long file.

    GitHub limits file size, so a day is split into .tar.aa, .tar.ab and so on.
    If the connection drops, we continue from the last byte we received.
    """

    def __init__(self, urls, start):
        self.urls = list(urls)
        self.part = 0
        self.position = start  # position inside the current part
        self.response = None
        self.total = 0

    def _open(self):
        try:
            self.response = open_range(self.urls[self.part], self.position)
        except urllib.error.HTTPError as error:
            if error.code != 416:  # 416: we asked for bytes after the end
                raise
            self.part += 1
            self.position = 0

    def read(self, size):
        failures = 0
        while self.part < len(self.urls):
            try:
                if self.response is None:
                    self._open()
                    continue
                data = self.response.read(size)
            except OSError:
                self.response = None
                failures += 1
                if failures > MAX_RETRIES:
                    raise
                time.sleep(2 ** min(failures, 5))
                continue
            if data:
                self.position += len(data)
                self.total += len(data)
                return data
            # No data: either the part ended or the connection closed early.
            # Asking again from this position tells us which one it was.
            self.response = None
        return b""


def list_parts(date):
    """Return the addresses of every part that exists for this day."""
    first = URL.format(year=date[:4], tag=date.replace("-", "."))
    parts = []
    for letter in "abcdefghij":
        url = first[:-1] + letter
        try:
            with open_range(url, 0, 0):
                parts.append(url)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            break
    if not parts:
        raise SystemExit(f"No adsb.lol archive found for {date}")
    return parts


def iter_trace_bytes(reader):
    """Yield the compressed trace file of one aircraft at a time."""
    with tarfile.open(fileobj=reader, mode="r|") as archive:
        for member in archive:
            if member.isfile() and "/trace_full_" in member.name:
                yield archive.extractfile(member).read()


def count_normal_points(trace_file):
    """Count airborne ADS-B points with normal NIC, anywhere in the world.

    An aircraft with zero normal points all day probably has old or faulty
    equipment, so its low NIC tells us nothing about jamming.
    """
    return sum(
        1 for point in trace_file.get("trace", [])
        if point[DETAILS] is not None
        and point[ALTITUDE] != "ground"
        and (point[SOURCE] or "").startswith("adsb")
        and point[DETAILS].get("nic", 0) >= NORMAL_NIC
    )


def region_rows(trace_file, box, start, end):
    """Turn one trace into rows, keeping points inside the box and time window.

    Only about one point in four carries a details object with NIC and NACp.
    The others have a position but no quality value, so they are skipped.
    """
    rows = []
    for point in trace_file.get("trace", []):
        details = point[DETAILS]
        if details is None or not inside(point, box):
            continue
        timestamp = trace_file["timestamp"] + point[TIME_OFFSET]
        if not start <= timestamp < end:
            continue
        altitude = point[ALTITUDE]
        rows.append({
            "icao": trace_file["icao"],
            "time": timestamp,
            "lat": point[LAT],
            "lon": point[LON],
            "on_ground": altitude == "ground",
            "altitude_ft": None if altitude == "ground" else altitude,
            "source": point[SOURCE] or "unknown",
            "nic": details.get("nic"),
            "nac_p": details.get("nac_p"),
            "adsb_version": details.get("version"),
        })
    if rows:
        normal_points = count_normal_points(trace_file)
        for row in rows:
            row["normal_points_day"] = normal_points
    return rows


def process_trace(job):
    """Decode one trace file and filter it. Runs in a worker process."""
    raw, box, start, end = job
    return region_rows(json.loads(gzip.decompress(raw)), box, start, end)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", default="2026-12-23", help="YYYY-MM-DD (UTC)")
    parser.add_argument("--region", default="baltic", choices=REGIONS)
    parser.add_argument("--start-hour", type=int, default=0, help="UTC, included")
    parser.add_argument("--end-hour", type=int, default=24, help="UTC, not included")
    parser.add_argument("--out", type=Path, help="default: data/<region>_<date>.parquet")
    args = parser.parse_args()
    out = args.out or Path("data") / f"{args.region}_{args.date}.parquet"

    midnight = pd.Timestamp(args.date, tz="UTC").timestamp()
    start = midnight + args.start_hour * 3600
    end = midnight + args.end_hour * 3600

    parts = list_parts(args.date)
    print(f"{len(parts)} archive part(s), looking for the start of the traces...")
    reader = ArchiveReader(parts, find_traces_offset(parts[0]))

    box = REGIONS[args.region]
    rows, aircraft = [], 0
    with ProcessPoolExecutor() as pool:
        # One batch at a time, so the download never piles up in memory.
        traces = iter_trace_bytes(reader)
        while batch := list(islice(traces, BATCH_SIZE)):
            jobs = [(raw, box, start, end) for raw in batch]
            for found in pool.map(process_trace, jobs, chunksize=25):
                rows.extend(found)
            aircraft += len(batch)
            if aircraft % 4000 == 0:
                print(f"{reader.total / 1e6:6.0f} MB read, {aircraft} aircraft checked, "
                      f"{len(rows)} points kept", flush=True)
    if not rows:
        raise SystemExit("No points found for this region and time window")

    table = pd.DataFrame(rows)
    table["time"] = pd.to_datetime(table["time"], unit="s", utc=True)
    table = table.astype({"altitude_ft": "float32", "nic": "Int8", "nac_p": "Int8",
                          "adsb_version": "Int8", "source": "category"})
    table = table.sort_values(["icao", "time"], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"{aircraft} aircraft checked worldwide")
    print(f"Saved {len(table)} points from {table['icao'].nunique()} aircraft to {out} "
          f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
