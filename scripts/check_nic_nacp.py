"""Check whether NIC and NACp exist in an adsb.lol daily history file.

The daily archive starts with about 0.8 GB of heatmap files that we do not need.
We jump over them, then stream a limited sample of the aircraft traces (default
300 MB). Nothing is saved to disk, and only one aircraft is in memory at a time.
Uses the Python standard library only.

Usage:
    python check_nic_nacp.py
    python check_nic_nacp.py --date 2026-12-23 --max-mb 300

Data: adsb.lol, Open Database License (ODbL) 1.0.
"""
import argparse
import gzip
import json
import tarfile
import urllib.request
from collections import Counter

URL = ("https://github.com/adsblol/globe_history_{year}/releases/download/"
       "v{tag}-planes-readsb-prod-0/v{tag}-planes-readsb-prod-0.tar.aa")

# (south, north, west, east) in degrees
REGIONS = {
    "world": (-90, 90, -180, 180),
    "baltic": (53.0, 60.0, 14.0, 30.0),
    # Stage 3: a jammer can reach aircraft 400 km away, so look further out.
    "baltic_wide": (51.0, 62.0, 10.0, 34.0),
    "kaliningrad": (53.5, 56.0, 18.0, 24.0),
    # Little interference expected: used as quiet background in stage 2.
    "germany": (47.0, 54.0, 5.0, 14.0),
}

# Positions of values inside one trace point (see readsb README-json.md)
LAT, LON, DETAILS, SOURCE = 1, 2, 8, 9


class LimitedReader:
    """Wrap a download and pretend the file ends after max_bytes."""

    def __init__(self, stream, max_bytes):
        self.stream = stream
        self.left = max_bytes

    def read(self, size):
        data = self.stream.read(min(size, self.left))
        self.left -= len(data)
        return data


def open_range(url, start, end=""):
    """Ask the server for bytes start..end only, instead of the whole file."""
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    response = urllib.request.urlopen(request, timeout=60)
    if response.status != 206:
        raise RuntimeError("Server ignored the byte range request")
    return response


def find_traces_offset(url):
    """Walk the tar headers (512 bytes each) until the traces folder starts."""
    offset = 0
    while True:
        with open_range(url, offset, offset + 511) as response:
            header = tarfile.TarInfo.frombuf(response.read(), "utf-8", "strict")
        if header.name.startswith("./traces"):
            return offset
        # File contents are padded to a multiple of 512 bytes.
        offset += 512 + (header.size + 511) // 512 * 512


def iter_aircraft(url, max_bytes):
    """Yield one decoded trace (one aircraft, one day) at a time."""
    # GitHub redirects to a storage server: resolve that address once.
    with open_range(url, 0, 0) as response:
        url = response.url
    offset = find_traces_offset(url)
    print(f"Skipped {offset / 1e6:.0f} MB of files that are not traces")
    with open_range(url, offset) as response:
        reader = LimitedReader(response, max_bytes)
        try:
            with tarfile.open(fileobj=reader, mode="r|") as archive:
                for member in archive:
                    if not (member.isfile() and "/trace_full_" in member.name):
                        continue
                    raw = archive.extractfile(member).read()
                    yield member.name, json.loads(gzip.decompress(raw))
        except (tarfile.ReadError, EOFError):
            # Expected: we cut the archive, so the last file is incomplete.
            if reader.left > 0:
                raise


def inside(point, box):
    south, north, west, east = box
    return south <= point[LAT] <= north and west <= point[LON] <= east


def percent(part, whole):
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", default="2026-12-23", help="YYYY-MM-DD")
    parser.add_argument("--max-mb", type=int, default=300)
    args = parser.parse_args()

    url = URL.format(year=args.date[:4], tag=args.date.replace("-", "."))
    print("Reading", args.max_mb, "MB from", url)

    stats = {name: Counter() for name in REGIONS}
    aircraft = {name: Counter() for name in REGIONS}
    nic_values = {name: Counter() for name in REGIONS}
    nacp_values = {name: Counter() for name in REGIONS}
    sources = {name: Counter() for name in REGIONS}
    example = None

    for file_name, trace_file in iter_aircraft(url, args.max_mb * 1_000_000):
        for name, box in REGIONS.items():
            points = [p for p in trace_file.get("trace", []) if inside(p, box)]
            if not points:
                continue
            count = stats[name]
            seen_nic = seen_nacp = False
            for point in points:
                count["points"] += 1
                details = point[DETAILS]
                if details is None:
                    continue
                count["details"] += 1
                source = point[SOURCE] or "unknown"
                sources[name][source] += 1
                is_adsb = source.startswith("adsb")
                count["adsb"] += is_adsb
                if "nic" in details:
                    seen_nic = True
                    count["nic"] += 1
                    count["adsb_nic"] += is_adsb
                    if is_adsb:
                        nic_values[name][details["nic"]] += 1
                if "nac_p" in details:
                    seen_nacp = True
                    count["nac_p"] += 1
                    count["adsb_nac_p"] += is_adsb
                    if is_adsb:
                        nacp_values[name][details["nac_p"]] += 1
                if example is None and "nic" in details and "nac_p" in details:
                    example = (file_name, trace_file["icao"], point)
            aircraft[name]["total"] += 1
            aircraft[name]["nic"] += seen_nic
            aircraft[name]["nac_p"] += seen_nacp

    if example:
        print("\nExample record (point[8] holds nic and nac_p):")
        print("  file:", example[0], " icao:", example[1])
        print("  point:", json.dumps(example[2]))
    else:
        print("\nNo record with both nic and nac_p was found.")

    for name in REGIONS:
        c, a = stats[name], aircraft[name]
        print(f"\n== {name} ==")
        print(f"aircraft: {a['total']}  with nic: {percent(a['nic'], a['total'])}"
              f"  with nac_p: {percent(a['nac_p'], a['total'])}")
        print(f"points: {c['points']}  with a details object: "
              f"{percent(c['details'], c['points'])}")
        print(f"details objects: {c['details']}  with nic: "
              f"{percent(c['nic'], c['details'])}  with nac_p: "
              f"{percent(c['nac_p'], c['details'])}")
        print(f"ADS-B details only: {c['adsb']}  with nic: "
              f"{percent(c['adsb_nic'], c['adsb'])}  with nac_p: "
              f"{percent(c['adsb_nac_p'], c['adsb'])}")
        print("sources:", dict(sources[name].most_common()))
        print("nic values (ADS-B):", dict(sorted(nic_values[name].items())))
        print("nac_p values (ADS-B):", dict(sorted(nacp_values[name].items())))


if __name__ == "__main__":
    main()
