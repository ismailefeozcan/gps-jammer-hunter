"""Stage 4: write the data file of the 3D map with the time slider.

The page itself is docs/index.html. It draws what this script saves in
docs/viewer_data.js, so the map can be opened without a server.

For every three-hour window the file holds
  - the aircraft used as clues (place, height, low NIC or not, no aircraft address),
  - the share of aircraft with low NIC in each hexagon,
  - the possible source area. It is stored as an area only, never as a point.

Usage (first run extract_region.py and terrain.py for the region baltic_wide):
    python scripts/build_viewer.py --dates 2026-12-20 2026-12-21 2026-12-22 2026-12-23

Data: adsb.lol, Open Database License (ODbL) 1.0. Copernicus DEM GLO-90.
"""
import argparse
import json
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from build_map import BORDERS_FILE, CREDIT, MIN_AIRCRAFT, PLACE_LABELS, count_cells
from draw_source import TERRAIN_CREDIT, cell_size
from locate_source import AREAS, WINDOW_HOURS, locate, make_grid
from terrain import Terrain

# Windows (UTC start hour) whose estimate stayed in place, within 40 km, on all four days
# when a wider region was searched. In the others it jumped by more than 100 km on at
# least two days, so the page marks them as weak. Checked for 20 to 23 December 2026 only.
STEADY_HOURS = (3, 18, 21)


def pack_aircraft(clues):
    """Flat list: lat, lon (hundredths of a degree), height (m), affected (0 or 1), ..."""
    table = pd.DataFrame({
        "lat": (clues["lat"] * 100).round(), "lon": (clues["lon"] * 100).round(),
        "height": clues["altitude_m"].round(-1), "affected": clues["affected"]})
    # Sorted by place, so that the order says nothing about which aircraft it was.
    table = table.astype(int).sort_values(["lat", "lon", "height", "affected"])
    return table.to_numpy().ravel().tolist()


def pack_area(level):
    """One character for each grid place: 2 in the 50% area, 1 in the 90% area, else 0."""
    codes = (level < 0.9).astype(int) + (level < 0.5)
    return "".join(map(str, codes))


def pack_cells(points):
    """Hexagons with enough aircraft: [cell, aircraft, affected aircraft]."""
    cells = count_cells(points)
    cells = cells[cells["aircraft"] >= MIN_AIRCRAFT]
    return [[row.cell, int(row.aircraft), int(row.affected)] for row in cells.itertuples()]


def outline(cell):
    """Corners of a hexagon as [lon, lat]."""
    return [[round(lon, 3), round(lat, 3)] for lat, lon in h3.cell_to_boundary(cell)]


def describe_window(window, clues, summary, level, cells):
    """Everything the page shows for one position of the slider."""
    return {
        "start": f"{window:%Y-%m-%dT%H:%M}Z",
        "aircraft": int(summary["aircraft"]), "affected": int(summary["affected"]),
        "steady": window.hour in STEADY_HOURS,
        "area90_km2": None if level is None else int(summary["area90_km2"]),
        "area": None if level is None else pack_area(level),
        "clues": pack_aircraft(clues), "cells": cells}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dates", nargs="+", default=["2026-12-23"], help="YYYY-MM-DD (UTC)")
    parser.add_argument("--region", default="baltic_wide")
    parser.add_argument("--area", default="kaliningrad", choices=AREAS)
    parser.add_argument("--step-km", type=float, default=8)
    parser.add_argument("--out", type=Path, default=Path("docs/viewer_data.js"))
    args = parser.parse_args()

    terrain = Terrain.load(Path("data") / f"terrain_{args.region}.npz")
    jobs, results = locate(args.dates, args.region, args.area, args.step_km, terrain)
    cells = {}
    for date in args.dates:
        points = pd.read_parquet(Path("data") / f"{args.region}_{date}.parquet")
        for window, part in points.groupby(points["time"].dt.floor(f"{WINDOW_HOURS}h")):
            cells[window] = pack_cells(part)
    windows = [describe_window(window, clues, summary, level, cells[window])
               for (window, clues, *_), (summary, level) in zip(jobs, results)]

    source_box = AREAS[args.area][1]
    lat, lon = make_grid(source_box, args.step_km)
    high, wide = cell_size(lat, lon)
    used = sorted({cell for window in windows for cell, *_ in window["cells"]})
    data = {
        "window_hours": WINDOW_HOURS, "search_box": source_box, "min_aircraft": MIN_AIRCRAFT,
        "grid": {"south": lat.min() - high / 2, "west": lon.min() - wide / 2,
                 "high": high, "wide": wide, "columns": len(np.unique(lon))},
        "hexagons": {cell: outline(cell) for cell in used},
        "places": PLACE_LABELS, "credit": f"{CREDIT} {TERRAIN_CREDIT}",
        "borders": json.loads(BORDERS_FILE.read_text(encoding="utf-8")),
        "windows": windows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    args.out.write_text(f"// Derived from adsb.lol data, ODbL 1.0. Made by build_viewer.py\n"
                        f"const VIEWER_DATA = {text};\n", encoding="utf-8")
    weak = sum(not window["steady"] for window in windows)
    print(f"{len(windows)} windows, {weak} marked as weak")
    print(f"Saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
