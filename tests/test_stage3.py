"""Small cases for the source estimate, with answers we know in advance."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import evaluate_source
import locate_source
from terrain import Terrain, distance_bearing, flat_clearance

SEARCH = (53.0, 57.0, 17.0, 24.0)
TRUTH = (55.0, 20.5)
SEA = Terrain(np.zeros((800, 700), "float32"), south=51, west=13)


def hit_if_near(rng, count=400, reach_km=180):
    """Clues of aircraft at 10 km height: low NIC exactly within the reach."""
    clues = pd.DataFrame({"icao": [f"a{i}" for i in range(count)],
                          "lat": rng.uniform(52, 58, count), "lon": rng.uniform(15, 26, count),
                          "altitude_m": 10000.0})
    distance = distance_bearing(*TRUTH, clues["lat"], clues["lon"])[0] / 1000
    return clues.assign(affected=distance < reach_km)


def test_distance_and_direction():
    distance, bearing = distance_bearing(54, 20, 55, 20)
    assert distance == pytest.approx(111195, rel=1e-3)
    assert bearing == pytest.approx(0)
    assert distance_bearing(0, 20, 0, 21)[1] == pytest.approx(np.pi / 2)


def test_horizon_of_a_smooth_earth():
    # An aircraft at 10 km height is on the horizon of a ground antenna at 412 km.
    assert flat_clearance(412e3, 10000, 0) == pytest.approx(0, abs=50)
    assert flat_clearance(300e3, 10000, 0) > 0 > flat_clearance(500e3, 10000, 0)


def test_terrain_without_hills_equals_the_smooth_earth():
    distance = np.array([[50e3, 200e3, 390e3]])
    clear = SEA.clearance([55.0], [20.0], 20, distance, np.zeros((1, 3)), np.full((1, 3), 9000.0))
    assert clear == pytest.approx(flat_clearance(distance, 9000, 20), abs=150)


def test_a_mountain_hides_low_aircraft_behind_it_only():
    heights = np.zeros((800, 700), "float32")
    heights[420:425, :] = 2000    # a wall about 22 km north of the antenna
    wall = Terrain(heights, south=51, west=13)
    distance = np.array([[100e3, 100e3, 100e3, 10e3]])
    bearing = np.array([[0, np.pi, 0, 0]])           # north, south, north, north
    altitude = np.array([[5000.0, 5000, 12000, 3000]])
    clear = wall.clearance([55.0], [20.0], 20, distance, bearing, altitude)
    assert list(clear[0] > 0) == [False, True, True, True]


def test_clues_use_own_airborne_positions_only():
    start = pd.Timestamp("2026-12-23 12:00", tz="UTC")
    rows = [("a", 0, True, True), ("a", 1, True, True), ("a", 2, False, True),
            ("a", 12, False, True), ("m", 0, False, False)]
    points = pd.DataFrame([{"icao": i, "time": start + pd.Timedelta(minutes=m), "lat": 55.0,
                            "lon": 20.0, "altitude_ft": 30000.0, "is_low": low, "is_adsb": own}
                           for i, m, low, own in rows])
    clues = locate_source.make_clues(points)
    assert list(clues["icao"]) == ["a", "a"]
    assert list(clues["affected"]) == [True, False]


def test_known_jammer_is_found():
    clues = hit_if_near(np.random.default_rng(1))
    lat, lon, level, summary = locate_source.estimate(clues, SEARCH, 15)
    cell = distance_bearing(*TRUTH, lat, lon)[0].argmin()
    assert level[cell] < 0.9
    error = distance_bearing(*TRUTH, summary["least_squares_lat"],
                             summary["least_squares_lon"])[0] / 1000
    assert error < 25
    assert summary["explained"] > 0.5


def test_random_low_nic_is_not_explained():
    rng = np.random.default_rng(2)
    clues = hit_if_near(rng).assign(affected=rng.random(400) < 0.2)
    summary = locate_source.estimate(clues, SEARCH, 25)[3]
    assert summary["explained"] < 0.05
    assert summary["area90_km2"] > 50000


def test_credible_level_keeps_the_most_likely_places():
    level = locate_source.credible_level(np.array([0.1, 0.6, 0.3]))
    assert list(level < 0.5) == [False, True, False]
    assert list(level < 0.85) == [False, True, True]


def test_more_aircraft_do_not_add_endless_certainty():
    assert locate_source.evidence_weight(50) == locate_source.MAX_CLUE_WEIGHT
    assert 500 * locate_source.evidence_weight(500) == 2000 * locate_source.evidence_weight(2000)


def test_simulated_jammer_acts_near_and_not_below_the_horizon():
    start = pd.Timestamp("2026-12-23 12:00", tz="UTC")
    rows = [{"icao": f"{name}{i}", "time": start + pd.Timedelta(seconds=30 * k), "lat": lat,
             "lon": 20.5, "altitude_ft": altitude}
            for name, lat, altitude in (("near", 55.5, 35000), ("hidden", 57.0, 1000))
            for i in range(20) for k in range(10)]
    readings = evaluate_source.simulate(pd.DataFrame(rows), TRUTH, 400, np.random.default_rng(3))
    low = readings.groupby(readings["icao"].str.rstrip("0123456789"))["is_low"].mean()
    assert low["near"] > 0.8 > 0.2 > low["hidden"]
