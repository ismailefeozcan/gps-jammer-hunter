"""Stage 2 check on real data, with a signal the rule does not use.

Near a jammer, some aircraft should lose GPS completely. Ground receivers can
then still locate them (MLAT), but the aircraft sends no position of its own.
So around "shared" events we expect more MLAT-only aircraft than usual for that
place, and around "single" events we do not.

"Usual" is the average of the same hexagons at other times of the same day. This
matters because MLAT coverage differs from place to place.

Usage:
    python scripts/check_lost_positions.py --dates 2026-12-20 2026-12-22 2026-12-23
"""
import argparse
from pathlib import Path

import pandas as pd

from build_map import MIN_POINTS, prepare_points
from check_nic_nacp import REGIONS
from classify_events import (MIN_OTHERS_SINGLE, SLOT, add_slots, apply_rule,
                             count_others, find_events)

MIN_USUAL = 10  # sightings needed at other times to know what is usual


def lost_by_event(points):
    """For each event: neighbours seen, how many were lost, how many is usual."""
    usable = prepare_points(points)
    adsb = add_slots(usable)
    low, events = find_events(adsb)
    events = count_others(adsb, low, events)
    events["label"] = apply_rule(events)

    usable["slot"] = usable["time"].dt.floor(SLOT)
    seen = usable.groupby(["cell", "slot", "icao"])[["is_adsb", "is_mlat"]].sum()
    seen = seen[(seen["is_adsb"] > 0) | (seen["is_mlat"] >= MIN_POINTS)].reset_index()
    seen["lost"] = seen["is_adsb"] == 0
    now = seen.groupby(["cell", "slot"])["lost"].agg(lost_now="sum", seen_now="size")
    day = now.groupby("cell").sum()
    day.columns = ["lost_day", "seen_day"]

    pairs = low[["event", "icao", "cell", "slot"]].drop_duplicates()
    pairs = pairs.merge(seen[["cell", "slot", "icao", "lost"]], on=["cell", "slot"],
                        suffixes=("", "_other"))
    pairs = pairs[pairs["icao"] != pairs["icao_other"]]
    pairs = pairs.join(now, on=["cell", "slot"]).join(day, on="cell")
    other_times = pairs["seen_day"] - pairs["seen_now"]
    pairs["usual"] = (pairs["lost_day"] - pairs["lost_now"]) / other_times
    pairs = pairs[other_times >= MIN_USUAL]
    result = events.join(pairs.groupby("event").agg(
        neighbours=("lost", "size"), lost=("lost", "sum"), usual=("usual", "sum")))
    # "single" needs several visible neighbours. Ask the same of every label,
    # otherwise the comparison would favour "single" by construction.
    return result[result["others"] >= MIN_OTHERS_SINGLE]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dates", nargs="+", default=["2026-12-23"])
    parser.add_argument("--region", default="baltic", choices=REGIONS)
    args = parser.parse_args()
    tables = [lost_by_event(pd.read_parquet(
        Path("data") / f"{args.region}_{date}.parquet")).assign(date=date)
        for date in args.dates]
    events = pd.concat(tables)
    for keys in (["label"], ["date", "label"]):
        total = events.groupby(keys)[["neighbours", "lost", "usual"]].sum()
        total.insert(0, "events", events.groupby(keys).size())
        total["lost_percent"] = 100 * total["lost"] / total["neighbours"]
        total["usual_percent"] = 100 * total["usual"] / total["neighbours"]
        print(total.drop(columns=["lost", "usual"]).round(1).to_string(), "\n")


if __name__ == "__main__":
    main()
