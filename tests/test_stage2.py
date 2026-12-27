"""Small hand-made cases for the event rule, with answers we know in advance."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import classify_events
import evaluate_events

START = pd.Timestamp("2026-12-23 12:00", tz="UTC")


def flight(icao, nics, lat=55.0, minute=0, source="adsb_icao", normal=5):
    return [{"icao": icao, "time": START + pd.Timedelta(minutes=minute + i), "lat": lat,
             "lon": 20.0, "altitude_ft": 30000.0, "on_ground": False, "source": source,
             "nic": nic, "normal_points_day": normal} for i, nic in enumerate(nics)]


def label_of(rows, icao="target"):
    table = pd.DataFrame(rows).astype({"nic": "Int8"})
    events = classify_events.classify(table).set_index("icao")
    return events.loc[icao, "label"]


def others(low, normal, **where):
    rows = []
    for i in range(low):
        rows += flight(f"low{i}", [0, 0, 0], **where)
    for i in range(normal):
        rows += flight(f"ok{i}", [8, 8, 8], **where)
    return rows


def test_many_affected_neighbours_give_shared():
    assert label_of(flight("target", [0, 0, 0]) + others(3, 3)) == "shared"


def test_normal_neighbours_give_single():
    assert label_of(flight("target", [0, 0, 0]) + others(0, 6)) == "single"


def test_little_evidence_gives_unclear():
    assert label_of(flight("target", [0, 0, 0])) == "unclear"
    assert label_of(flight("target", [0, 0, 0]) + others(1, 1)) == "unclear"
    assert label_of(flight("target", [0, 0, 0]) + others(0, 4)) == "unclear"


def test_far_or_later_aircraft_do_not_count():
    assert label_of(flight("target", [0, 0, 0]) + others(4, 0, lat=59.0)) == "unclear"
    assert label_of(flight("target", [0, 0, 0]) + others(4, 0, minute=90)) == "unclear"


def test_mlat_and_always_low_neighbours_are_no_evidence():
    rows = flight("target", [0, 0, 0])
    for i in range(4):
        rows += flight(f"m{i}", [0, 0, 0], source="mlat")
        rows += flight(f"old{i}", [0, 0, 0], normal=0)
    assert label_of(rows) == "unclear"


def test_long_gap_splits_events_and_one_low_reading_is_no_event():
    rows = (flight("a", [0, 0, 8]) + flight("a", [0, 0], minute=40)
            + flight("b", [8, 0, 8]))
    events = classify_events.classify(pd.DataFrame(rows).astype({"nic": "Int8"}))
    assert list(events["icao"]) == ["a", "a"]


def test_radio_horizon_known_value():
    # 10 km high aircraft, antenna on the ground: 4.12 * sqrt(10000) = 412 km.
    assert evaluate_events.radio_horizon_km(np.array([10000 / 0.3048]), 0) == pytest.approx([412])


def test_methods_are_compared_at_the_same_false_alarm_rate():
    truth = np.array([True] * 10 + [False] * 100)
    scores = np.r_[np.full(10, 0.9), np.linspace(0, 1, 100)]
    flagged = evaluate_events.flag_like_rule(scores, np.ones(110, bool), truth, 0.05)
    assert flagged[~truth].mean() <= 0.05
    assert not evaluate_events.flag_like_rule(scores, np.zeros(110, bool), truth, 0.05).any()
