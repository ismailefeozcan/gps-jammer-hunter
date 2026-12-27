"""Stage 3: in which area could the source of the interference be?

Every aircraft gives a clue. One with low NIC must be able to "see" the jammer.
One with normal NIC is probably below its horizon or far away from it. We try
every place on a grid and ask how well a jammer there would explain all clues.

The answer is an area, not a point. The "90% area" holds 90% of the probability in
our model. That is not a promise: on imaginary jammers the true place was inside it
in 100% of the Baltic cases but only 73% of the Alps cases (evaluate_source.py).

ONE jammer is assumed. If there are several, or a moving one, the area is wrong.

Usage (first run extract_region.py and terrain.py for the region baltic_wide):
    python scripts/locate_source.py --dates 2026-12-23

Data: adsb.lol, Open Database License (ODbL) 1.0. Copernicus DEM GLO-90.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit

from build_map import CREDIT, prepare_points
from draw_source import TERRAIN_CREDIT, draw_html, draw_png
from terrain import Terrain, distance_bearing, flat_clearance

BLOCK = "10min"            # one clue = one aircraft in ten minutes
WINDOW_HOURS = 3           # one estimate for each three hours
MIN_AFFECTED_AIRCRAFT = 5  # with fewer we give no estimate
ANTENNA_M = 20.0           # assumed height above the ground
KM_PER_DEGREE = 111.2

# Model of one clue. Chosen by reasoning, not fitted.
SOFT_HORIZON_M = 300.0     # the horizon is not a sharp edge
SOFT_POWER_DB = 3.0        # receivers and antennas differ
REACHES_KM = np.geomspace(30, 1500, 14)    # unknown power, as a distance
MIXES = [(high, low) for high in (0.3, 0.6, 0.95) for low in (0.02, 0.1)]
# Clues are not independent: one aircraft gives several, and our model is wrong in the
# same way for all of them. A thousand aircraft must not make us a thousand times as
# sure. So a clue counts at most 0.3, and all aircraft together at most as much as
# this many. The number was set on imaginary jammers of 20 December.
MAX_CLUE_WEIGHT = 0.3
AIRCRAFT_BUDGET = 100

# (south, north, west, east): where aircraft are used, and where a source may be.
# Aircraft further north or east are left out: other sources are likely there.
AREAS = {
    "kaliningrad": ((51.0, 57.5, 12.0, 25.5), (52.5, 57.0, 15.0, 25.0)),
}


def make_clues(points):
    """One row per aircraft and ten minutes. Needs columns from prepare_points."""
    adsb = points[points["is_adsb"] & points["altitude_ft"].notna()]
    clues = adsb.groupby(["icao", adsb["time"].dt.floor(BLOCK)]).agg(
        lat=("lat", "mean"), lon=("lon", "mean"), altitude_ft=("altitude_ft", "mean"),
        low=("is_low", "mean")).reset_index()
    clues["affected"] = clues["low"] >= 0.5
    clues["altitude_m"] = clues["altitude_ft"].clip(lower=0) * 0.3048
    return clues


def inside(table, box):
    south, north, west, east = box
    return table[table["lat"].between(south, north) & table["lon"].between(west, east)]


def make_grid(box, step_km):
    """Centres of roughly square cells. Returns two flat arrays."""
    south, north, west, east = box
    step_lat = step_km / KM_PER_DEGREE
    step_lon = step_lat / np.cos(np.radians((south + north) / 2))
    lat = np.arange(south + step_lat / 2, north, step_lat)
    lon = np.arange(west + step_lon / 2, east, step_lon)
    lat, lon = np.meshgrid(lat, lon, indexing="ij")
    return lat.ravel(), lon.ravel()


def geometry(lat, lon, clues, terrain=None):
    """Distance (km) and height above the horizon (m): places x clues."""
    distance, bearing = distance_bearing(
        np.asarray(lat)[:, None], np.asarray(lon)[:, None],
        clues["lat"].to_numpy()[None], clues["lon"].to_numpy()[None])
    altitude = clues["altitude_m"].to_numpy()[None]
    if terrain is None:
        clear = flat_clearance(distance, altitude, ANTENNA_M)
    else:
        clear = terrain.clearance(lat, lon, ANTENNA_M, distance, bearing, altitude)
    return distance / 1000, clear


def in_reach(distance_km, reach_km):
    """Free space: power falls with the square of the distance (20 log10)."""
    margin_db = 20 * (np.log10(reach_km) - np.log10(np.maximum(distance_km, 1)))
    return expit(margin_db / SOFT_POWER_DB)


def score_places(lat, lon, clues, terrain=None, use_power=True):
    """Log-likelihood of every grid place, averaged over the unknown settings."""
    distance, clear = geometry(lat, lon, clues, terrain)
    distance = distance.astype("float32")
    visible = expit(clear / SOFT_HORIZON_M).astype("float32")
    hit = clues["affected"].to_numpy()
    scores = []
    for reach in REACHES_KM if use_power else [None]:
        seen = visible if reach is None else (
            visible * in_reach(distance, reach)).astype("float32")
        for high, low in MIXES:
            chance = low + (high - low) * seen
            scores.append(np.log(chance[:, hit]).sum(axis=1)
                          + np.log1p(-chance[:, ~hit]).sum(axis=1))
    return np.array(scores)   # settings x places


def evidence_weight(aircraft, budget=AIRCRAFT_BUDGET):
    """How much one clue counts, see AIRCRAFT_BUDGET."""
    return min(MAX_CLUE_WEIGHT, budget / aircraft)


def to_probability(scores, weight):
    """Turn scores into a probability for each place (they add up to 1)."""
    scaled = scores * weight
    total = np.exp(scaled - scaled.max()).sum(axis=0)
    return total / total.sum()


def credible_level(probability):
    """For each place: how large an area must be before it contains this place.

    Places with a level up to 0.9 form the smallest area with 90% probability.
    """
    order = np.argsort(-probability)
    level = np.empty(len(probability))
    level[order] = np.cumsum(probability[order]) - probability[order]
    return level


def explained_share(scores, clues):
    """0: a jammer explains nothing more than "every aircraft has equal odds".

    1 would be a perfect explanation. Real and imaginary cases can be compared: a
    much lower value in real data means that one jammer is not the whole story.
    """
    share = clues["affected"].mean()
    count = len(clues)
    equal_odds = count * (share * np.log(share) + (1 - share) * np.log(1 - share))
    return 1 - scores.max() / equal_odds


def fit_least_squares(lat, lon, scores, clues, terrain=None):
    """Best single point, starting from the best grid place.

    Unknowns: place, reach, and the share of affected aircraft inside and outside
    the reach. Returns the point and its formal 95% ellipse radius (km).
    """
    setting, place = np.unravel_index(np.argmax(scores), scores.shape)
    reach = REACHES_KM[setting // len(MIXES)]
    high, low = MIXES[setting % len(MIXES)]
    lat0, lon0 = lat[place], lon[place]
    km_lon = KM_PER_DEGREE * np.cos(np.radians(lat0))
    hit = clues["affected"].to_numpy(float)

    def residuals(x):
        distance, clear = geometry([lat0 + (x[0] - 1) * 100 / KM_PER_DEGREE],
                                   [lon0 + (x[1] - 1) * 100 / km_lon], clues, terrain)
        seen = expit(clear / SOFT_HORIZON_M) * in_reach(distance, np.exp(x[2]))
        return hit - (x[4] + (x[3] - x[4]) * seen[0])

    # x[0] and x[1] are the place in units of 100 km, and 1 means "at the start".
    # A relative step of 0.01 is then 1 km, as coarse as the terrain grid.
    fit = least_squares(
        residuals, [1, 1, np.log(reach), high, low], diff_step=0.01,
        bounds=([-1, -1, np.log(20), 0.1, 0], [3, 3, np.log(3000), 1, 0.3]))
    freedom = max(len(hit) - 5, 1)
    covariance = np.linalg.pinv(fit.jac.T @ fit.jac) * (2 * fit.cost / freedom)
    radius = 100 * np.sqrt(5.99 * np.linalg.eigvalsh(covariance[:2, :2]).max())
    return (lat0 + (fit.x[0] - 1) * 100 / KM_PER_DEGREE,
            lon0 + (fit.x[1] - 1) * 100 / km_lon, radius)


def estimate(clues, source_box, step_km, terrain=None):
    """Grid, probability and summary for one time window."""
    lat, lon = make_grid(source_box, step_km)
    scores = score_places(lat, lon, clues, terrain)
    probability = to_probability(scores, evidence_weight(clues["icao"].nunique()))
    level = credible_level(probability)
    south, north, west, east = source_box
    edge = step_km * 1.5 / KM_PER_DEGREE
    at_edge = ((lat < south + edge) | (lat > north - edge)
               | (lon < west + 2 * edge) | (lon > east - 2 * edge))
    fit_lat, fit_lon, _ = fit_least_squares(lat, lon, scores, clues, terrain)
    summary = {
        "best_lat": lat[probability.argmax()], "best_lon": lon[probability.argmax()],
        "least_squares_lat": fit_lat, "least_squares_lon": fit_lon,
        "area50_km2": (level < 0.5).sum() * step_km ** 2,
        "area90_km2": (level < 0.9).sum() * step_km ** 2,
        "probability_at_edge": probability[at_edge].sum(),
        "explained": explained_share(scores, clues)}
    return lat, lon, level, summary


def run_window(job):
    window, clues, source_box, step_km, terrain = job
    row = {"window": window, "aircraft": clues["icao"].nunique(),
           "affected": clues.loc[clues["affected"], "icao"].nunique()}
    if row["affected"] < MIN_AFFECTED_AIRCRAFT:
        return row, None
    *_, level, summary = estimate(clues, source_box, step_km, terrain)
    return row | summary, level


def locate(dates, region, area, step_km, terrain=None):
    """One estimate for every time window of the given days.

    Returns the jobs (window, clues, ...) and, in the same order, the results of run_window.
    """
    data_box, source_box = AREAS[area]
    jobs = []
    for date in dates:
        points = pd.read_parquet(Path("data") / f"{region}_{date}.parquet")
        clues = inside(make_clues(prepare_points(points)), data_box)
        for window, part in clues.groupby(clues["time"].dt.floor(f"{WINDOW_HOURS}h")):
            jobs.append((window, part, source_box, step_km, terrain))
    with ProcessPoolExecutor() as pool:
        return jobs, list(pool.map(run_window, jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dates", nargs="+", default=["2026-12-23"], help="YYYY-MM-DD (UTC)")
    parser.add_argument("--region", default="baltic_wide")
    parser.add_argument("--area", default="kaliningrad", choices=AREAS)
    parser.add_argument("--step-km", type=float, default=8)
    parser.add_argument("--no-terrain", action="store_true", help="smooth Earth, no hills")
    parser.add_argument("--out-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()

    source_box = AREAS[args.area][1]
    terrain = None
    if not args.no_terrain:
        terrain = Terrain.load(Path("data") / f"terrain_{args.region}.npz")
    _, results = locate(args.dates, args.region, args.area, args.step_km, terrain)
    table = pd.DataFrame([row for row, _ in results])
    levels = [level for _, level in results if level is not None]
    if not levels:
        raise SystemExit("Too few affected aircraft in every window, so no estimate")

    lat, lon = make_grid(source_box, args.step_km)
    percent = 100 * (np.array(levels) < 0.9).mean(axis=0)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"source_{args.area}_{min(args.dates)}"
    located = table.dropna(subset=["best_lat"])
    credit = CREDIT if terrain is None else f"{CREDIT} {TERRAIN_CREDIT}"
    draw_png(lat, lon, percent, located, source_box, credit, f"{out}.png")
    draw_html(lat, lon, percent, located, source_box, credit, f"{out}.html")
    table.to_csv(f"{out}.csv", index=False, float_format="%.3f")
    print(table.to_string(index=False, float_format="%.2f"))
    top = percent.argmax()
    print(f"Best agreement: {percent[top]:.0f}% of {len(levels)} windows, around "
          f"{lat[top]:.1f}N {lon[top]:.1f}E")
    print(f"Saved {out}.html, .png and .csv")


if __name__ == "__main__":
    main()
