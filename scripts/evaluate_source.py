"""Stage 3 test: do we find imaginary jammers, and is the 90% area honest?

The routes of the aircraft are real. Their NIC values are not used: we make new
ones with an imaginary jammer at a place that we know. Then we hide the place,
estimate it, and compare.

The simulation is richer than the model of the estimator, on purpose. Otherwise
the test would only show that the estimator can undo its own formula:
  - each aircraft has its own sensitivity, and some hardly notice the jammer
  - fading changes over time
  - low NIC stays for a while after the aircraft leaves the jammed area
  - some strongly jammed aircraft disappear, because they send no position
  - some aircraft have low NIC for no reason
  - the jammer is not always on during the whole window
  - the antenna height differs from the assumed one

Usage (needs baltic_wide and germany for 2026-12-20, 2026-12-22 and 2026-12-23,
and terrain.py for both regions):
    python scripts/evaluate_source.py
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from build_map import prepare_points
from locate_source import (AIRCRAFT_BUDGET, AREAS, MIN_AFFECTED_AIRCRAFT, WINDOW_HOURS,
                           credible_level, evidence_weight, explained_share, fit_least_squares,
                           inside, make_clues, make_grid, score_places, to_probability)
from terrain import Terrain, distance_bearing, flat_clearance

CALIBRATION_DAY = "2026-12-20"
TEST_DAYS = ["2026-12-22", "2026-12-23"]
BUDGETS = [40, 70, 100, 140, 200]   # tried on the calibration day only
STEP_KM = 12
# Low places in the Alps and north of them: here hills should matter.
ALPS = ((47.0, 50.5, 5.0, 14.0), (47.1, 49.0, 7.5, 13.5))


def simulate(points, place, reach_km, rng, terrain=None, antenna_m=20.0, on=1.0,
             susceptible=1.0):
    """Give every reading a new NIC state. Returns the readings that survive."""
    lat, lon = place
    distance, bearing = distance_bearing(lat, lon, points["lat"].to_numpy(),
                                         points["lon"].to_numpy())
    altitude = points["altitude_ft"].clip(lower=0).to_numpy() * 0.3048
    if terrain is None:
        clear = flat_clearance(distance, altitude, antenna_m)
    else:
        clear = terrain.clearance([lat], [lon], antenna_m, distance[None], bearing[None],
                                  altitude[None])[0]
    time = (points["time"] - points["time"].min()).dt.total_seconds().to_numpy()
    first, last = time.min(), time.max()
    start = first + rng.uniform(0, 1 - on) * (last - first)
    running = (time >= start) & (time <= start + on * (last - first))
    # Power above the level where an average receiver starts to suffer.
    margin = 20 * np.log10(reach_km * 1000 / np.maximum(distance, 1000))
    margin = np.where((clear > 0) & running, margin, -99.0)

    low, lost = np.zeros(len(points), bool), np.zeros(len(points), bool)
    for rows in points.groupby("icao", sort=False).indices.values():
        own = margin[rows] + rng.normal(0, 6)          # this aircraft's receiver
        if rng.random() > susceptible:
            own = own - 99                             # hardly notices any jammer
        may_vanish = rng.random() < 0.7
        fading, recovers_at, fault_until = rng.normal(0, 4), -np.inf, -np.inf
        for i, row in enumerate(rows):
            wait = time[row] - time[rows[i - 1]] if i else 0
            keep = np.exp(-wait / 60)
            fading = keep * fading + np.sqrt(1 - keep ** 2) * rng.normal(0, 4)
            power = own[i] + fading
            if power > 0:
                recovers_at = time[row] + rng.exponential(60)
                lost[row] = may_vanish and power > 5
            if rng.random() < 1 - np.exp(-wait / 14400):   # about once in 4 hours
                fault_until = time[row] + rng.exponential(300)
            low[row] = power > 0 or time[row] < max(recovers_at, fault_until)
    result = points.assign(is_low=low, is_adsb=True)
    return result[~lost]


def one_case(job):
    """One imaginary jammer: simulate, estimate with each method, compare."""
    points, area, terrain, seed, true_terrain, second = job
    rng = np.random.default_rng(seed)
    data_box, source_box = area
    south, north, west, east = source_box
    # Keep the truth away from the edge of the searched area.
    place = (rng.uniform(south + 0.5, north - 0.5), rng.uniform(west + 0.8, east - 0.8))
    reach = np.exp(rng.uniform(np.log(80), np.log(600)))
    settings = dict(terrain=terrain if true_terrain else None,
                    antenna_m=rng.uniform(5, 50), on=rng.uniform(0.5, 1),
                    susceptible=rng.uniform(0.2, 1))
    readings = simulate(points, place, reach, rng, **settings)
    if second:   # another jammer of the same kind that the estimator does not expect
        other = (rng.uniform(south, north), rng.uniform(west, east))
        again = simulate(points, other, reach, rng, **settings)
        both = readings.index.intersection(again.index)
        readings = readings.loc[both].assign(
            is_low=readings.loc[both, "is_low"] | again.loc[both, "is_low"])
    clues = inside(make_clues(readings), data_box)
    affected = clues.loc[clues["affected"], "icao"].nunique()
    row = {"seed": seed, "reach_km": reach, "aircraft": clues["icao"].nunique(),
           "affected": affected}
    if affected < MIN_AFFECTED_AIRCRAFT:
        return [row | {"method": "none"}]

    lat, lon = make_grid(source_box, STEP_KM)
    cell = np.argmin(distance_bearing(*place, lat, lon)[0])

    def error(a, b):
        return float(distance_bearing(*place, a, b)[0]) / 1000

    hit = clues[clues["affected"]]
    rows = [row | {"method": "centre of affected aircraft",
                   "error_km": error(hit["lat"].mean(), hit["lon"].mean())}]
    methods = [("horizon only", None, False), ("horizon and power", None, True)]
    if true_terrain:
        methods.append(("horizon, power and terrain", terrain, True))
    for name, ground, use_power in methods:
        scores = score_places(lat, lon, clues, ground, use_power)
        result = row | {"method": name, "explained": explained_share(scores, clues)}
        for budget in BUDGETS:
            probability = to_probability(scores, evidence_weight(row["aircraft"], budget))
            level = credible_level(probability)
            result |= {f"level_{budget}": level[cell],
                       f"area90_{budget}": (level < 0.9).sum() * STEP_KM ** 2,
                       f"area50_{budget}": (level < 0.5).sum() * STEP_KM ** 2}
        # The error belongs to the weight limit that locate_source.py really uses.
        best = np.argmax(to_probability(scores, evidence_weight(row["aircraft"])))
        result["error_km"] = error(lat[best], lon[best])
        rows.append(result)
        if use_power:
            a, b, radius = fit_least_squares(lat, lon, scores, clues, ground)
            rows.append(row | {"method": f"{name}, least squares", "error_km": error(a, b),
                               "ellipse_km": radius})
    return rows


def load_windows(region, day, data_box):
    """All airborne positions, in three-hour windows with enough aircraft.

    MLAT positions are included here: only the route matters, NIC is replaced.
    """
    points = prepare_points(pd.read_parquet(Path("data") / f"{region}_{day}.parquet"))
    points = inside(points[points["altitude_ft"].notna()], data_box)
    windows = points.groupby(points["time"].dt.floor(f"{WINDOW_HOURS}h"))
    return [part.reset_index(drop=True) for _, part in windows
            if part["icao"].nunique() >= 50]


def summarise(table, budget=AIRCRAFT_BUDGET):
    """One row per method: typical error, honesty and size of the areas."""
    rows = []
    for method, part in table[table["method"] != "none"].groupby("method", sort=False):
        row = {"method": method, "cases": len(part),
               "median_error_km": part["error_km"].median(),
               "error_90_percent_km": part["error_km"].quantile(0.9)}
        if part[f"level_{budget}"].notna().any():
            row |= {"inside_50_area": (part[f"level_{budget}"] < 0.5).mean(),
                    "inside_90_area": (part[f"level_{budget}"] < 0.9).mean(),
                    "median_90_area_km2": part[f"area90_{budget}"].median()}
            row["median_explained"] = part["explained"].median()
        if part["ellipse_km"].notna().any():
            row["inside_formal_ellipse"] = (part["error_km"] < part["ellipse_km"]).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def make_jobs(name, region, days, area, cases, first_seed, hills=False, second=False):
    """Spread the cases evenly over the days and the three-hour windows."""
    windows = [w for day in days for w in load_windows(region, day, area[0])]
    terrain = Terrain.load(f"data/terrain_{region}.npz") if hills else None
    return [(name, (windows[i % len(windows)], area, terrain, first_seed + i, hills, second))
            for i in range(cases)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=int, default=64, help="per scenario")
    parser.add_argument("--only", help="run one scenario")
    parser.add_argument("--out", type=Path, default=Path("docs/stage3_test.csv"))
    parser.add_argument("--cases-out", type=Path, default=Path("data/stage3_cases.csv"))
    args = parser.parse_args()

    baltic = AREAS["kaliningrad"]
    scenarios = {
        "calibration": ("baltic_wide", [CALIBRATION_DAY], baltic, args.cases, 1000),
        "calibration, Alps": ("germany", [CALIBRATION_DAY], ALPS, args.cases, 1500, True),
        "one jammer": ("baltic_wide", TEST_DAYS, baltic, args.cases, 2000),
        "two jammers": ("baltic_wide", TEST_DAYS, baltic, args.cases, 3000, False, True),
        "Baltic with hills": ("baltic_wide", TEST_DAYS, baltic, args.cases, 4000, True),
        "Alps with hills": ("germany", TEST_DAYS, ALPS, args.cases, 6000, True),
    }
    results = []
    with ProcessPoolExecutor() as pool:
        for name, settings in scenarios.items():
            if args.only and name != args.only:
                continue
            jobs = make_jobs(name, *settings)
            for rows in pool.map(one_case, [job for _, job in jobs]):
                results += [row | {"scenario": name} for row in rows]
            print(f"{name}: done", flush=True)
    results = pd.DataFrame(results)
    results.round(4).to_csv(args.cases_out, index=False)
    tables = [summarise(part).assign(scenario=name)
              for name, part in results.groupby("scenario", sort=False)]
    for table in tables:
        print("\n" + table.drop(columns="scenario").round(2).to_string(index=False))
    pd.concat(tables).round(3).to_csv(args.out, index=False)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
