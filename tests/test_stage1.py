"""Small hand-made cases with answers we can work out ourselves."""
import sys
import urllib.error
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import build_map
import extract_region

BOX = (53.0, 60.0, 14.0, 30.0)


def make_points(icao, nics, source="adsb_icao", normal=5, on_ground=False):
    return [{"icao": icao, "lat": 55.0, "lon": 20.0, "on_ground": on_ground,
             "source": source, "nic": nic, "normal_points_day": normal} for nic in nics]


def count(rows):
    table = pd.DataFrame(rows).astype({"nic": "Int8"})
    return build_map.count_cells(table)


def test_share_counts_aircraft_not_points():
    rows = make_points("bad", [0] * 50)
    for i in range(4):
        rows += make_points(f"ok{i}", [8, 8])
    cell = count(rows).iloc[0]
    assert (cell["aircraft"], cell["affected"]) == (5, 1)
    assert cell["low_nic_percent"] == 20


def test_nic_7_is_normal_and_one_low_reading_is_ignored():
    cell = count(make_points("a", [7, 7, 7]) + make_points("b", [8, 3, 8])).iloc[0]
    assert (cell["aircraft"], cell["affected"]) == (2, 0)


def test_no_percentage_with_few_aircraft():
    cell = count(make_points("a", [0, 0])).iloc[0]
    assert pd.isna(cell["low_nic_percent"])
    assert build_map.colour_for(cell["low_nic_percent"]) == build_map.NO_DATA_COLOUR


def test_mlat_zero_is_not_low_nic():
    cell = count(make_points("a", [8, 8]) + make_points("m", [0, 0], "mlat")).iloc[0]
    assert (cell["aircraft"], cell["affected"], cell["mlat_only"]) == (1, 0, 1)


def test_ground_and_never_normal_aircraft_are_left_out():
    rows = (make_points("a", [8, 8]) + make_points("g", [0, 0], on_ground=True)
            + make_points("f", [0, 0], normal=0))
    cell = count(rows).iloc[0]
    assert (cell["aircraft"], cell["affected"]) == (1, 0)


def test_wilson_interval_known_values():
    # Textbook case: 5 of 10 gives about 0.237 to 0.763.
    assert build_map.wilson_interval(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-3)
    assert build_map.wilson_interval(0, 5)[0] == 0


def trace_point(offset, lat, nic, altitude=30000, source="adsb_icao"):
    details = None if nic is None else {"nic": nic, "nac_p": 9, "version": 2}
    return [offset, lat, 20.0, altitude, 400, 90, 0, 0, details, source]


def test_region_rows_filters_place_time_and_missing_details():
    trace = {"icao": "abc", "timestamp": 1000, "trace": [
        trace_point(0, 55, 3),       # kept
        trace_point(10, 55, None),   # no details object
        trace_point(20, 40, 8),      # outside the box, but a normal reading
        trace_point(30, 40, 0, source="mlat"),
        trace_point(500, 55, 8),     # outside the time window
    ]}
    rows = extract_region.region_rows(trace, BOX, 1000, 1100)
    assert [row["nic"] for row in rows] == [3]
    assert rows[0]["normal_points_day"] == 2


def test_reader_joins_parts_and_resumes_after_a_dropped_connection(monkeypatch):
    parts = {"aa": b"0123456789", "ab": b"abcde"}

    class Response:
        def __init__(self, data):
            self.data, self.reads = data, 0

        def read(self, size):
            self.reads += 1
            if self.reads == 2:
                raise ConnectionResetError
            chunk, self.data = self.data[:size], self.data[size:]
            return chunk

    def fake_open(url, start, end=""):
        if start >= len(parts[url]):
            raise urllib.error.HTTPError(url, 416, "past the end", None, None)
        return Response(parts[url][start:])

    monkeypatch.setattr(extract_region, "open_range", fake_open)
    monkeypatch.setattr(extract_region.time, "sleep", lambda _: None)
    reader = extract_region.ArchiveReader(["aa", "ab"], start=2)
    received = b""
    while data := reader.read(4):
        received += data
    assert received == b"23456789abcde"
