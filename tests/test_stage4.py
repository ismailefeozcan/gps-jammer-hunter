"""Small cases for the data file of the 3D map."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from build_viewer import describe_window, outline, pack_aircraft, pack_area

CLUES = pd.DataFrame({"icao": ["4b1234", "4b5678"], "lat": [55.126, 54.0], "lon": [20.5, 19.254],
                      "altitude_m": [10004.0, 3000.0], "affected": [True, False]})
SUMMARY = {"aircraft": 2, "affected": 1, "area90_km2": 128.0, "best_lat": 54.9, "best_lon": 20.1,
           "least_squares_lat": 54.9, "least_squares_lon": 20.1}


def window(hour, level=np.array([0.0, 0.6, 0.95])):
    return describe_window(pd.Timestamp(2026, 12, 20, hour, tz="UTC"), CLUES, SUMMARY, level, [])


def test_aircraft_are_packed_in_order_of_place():
    assert pack_aircraft(CLUES) == [5400, 1925, 3000, 0, 5513, 2050, 10000, 1]


def test_area_codes():
    assert pack_area(np.array([0.0, 0.49, 0.5, 0.89, 0.9, 1.0])) == "221100"


def test_day_and_midnight_are_weak():
    assert [hour for hour in range(0, 24, 3) if window(hour)["steady"]] == [3, 18, 21]


def test_page_gets_no_single_point_and_no_aircraft_address():
    text = json.dumps(window(18))
    assert "best" not in text and "least_squares" not in text and "4b1234" not in text


def test_window_without_an_estimate():
    empty = window(18, level=None)
    assert empty["area"] is None and empty["area90_km2"] is None


def test_outline_is_longitude_first():
    lon, lat = np.mean(outline("841f2d5ffffffff"), axis=0)
    assert len(outline("841f2d5ffffffff")) == 6 and lat > lon
