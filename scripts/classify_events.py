"""Stage 2: is a low-NIC event shared by nearby aircraft, or one aircraft's own?

An event is one aircraft reporting low NIC for a while. For each event we look
at the other aircraft in the same places at the same times:
  - many of them also have low NIC -> "shared"  (interference is a likely cause)
  - almost none of them has it     -> "single"  (the cause travels with the aircraft)
  - anything else                  -> "unclear" (too little evidence)

"single" is not always a device fault. GPS receivers can stay disturbed for a
long time after an aircraft leaves an interference area far away.

Usage:
    python scripts/classify_events.py --date 2026-12-23

Data: adsb.lol, Open Database License (ODbL) 1.0.
"""
import argparse
import json
from pathlib import Path

import folium
import h3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_map import BORDERS_FILE, CREDIT, MIN_POINTS, draw_base, prepare_points
from check_nic_nacp import REGIONS

RING = 2                 # how far we look: 2 hexagons around, about 200 km across
SLOT = "30min"           # aircraft are compared within the same half hour
MAX_GAP_SECONDS = 600    # low readings further apart than this are two events

# The rule. Chosen by reasoning, not fitted. See evaluate_events.py for its score.
MIN_AFFECTED_OTHERS = 2  # one other aircraft could be a coincidence
SHARED_SHARE = 0.3       # at least this share of the others is affected
SINGLE_SHARE = 0.1       # at most this share of the others is affected
MIN_OTHERS_SINGLE = 5    # with fewer others we cannot say "single"

# label: (colour, marker shape, text for the legend)
STYLES = {
    "unclear": ("#9a9a9a", "o", "unclear: too little evidence"),
    "single": ("#2a6fb5", "s", "single: only this aircraft"),
    "shared": ("#c95a1c", "^", "shared: nearby aircraft too"),
}
WARNING = "Shared low NIC suggests interference. It does not prove it."


def add_slots(points):
    """Keep the aircraft's own positions (ADS-B) and add the half-hour slot."""
    adsb = points[points["is_adsb"]].sort_values(["icao", "time"], ignore_index=True)
    adsb["slot"] = adsb["time"].dt.floor(SLOT)
    return adsb


def find_events(adsb):
    """Group the low readings of each aircraft into events.

    Returns the low readings with an event number, and one row per event.
    """
    low = adsb[adsb["is_low"]].copy()
    gap = low.groupby("icao")["time"].diff().dt.total_seconds()
    low["event"] = (gap.isna() | (gap > MAX_GAP_SECONDS)).cumsum()
    low = low[low.groupby("event")["icao"].transform("size") >= MIN_POINTS]
    events = low.groupby("event").agg(
        icao=("icao", "first"), start=("time", "min"), end=("time", "max"),
        lat=("lat", "median"), lon=("lon", "median"),
        altitude_ft=("altitude_ft", "median"), low_readings=("nic", "size"))
    return low, events


def count_others(adsb, low, events, ring=RING):
    """For each event, count the other aircraft nearby and how many had low NIC.

    Nearby means the same half hour, and at most `ring` hexagons away.
    ring=0 is the same hexagon only, ring=1 adds its six neighbours.
    """
    visited = low[["event", "icao", "cell", "slot"]].drop_duplicates()
    near = {cell: list(h3.grid_disk(cell, ring)) for cell in visited["cell"].unique()}
    visited = visited.assign(cell=visited["cell"].map(near)).explode("cell")
    visited = visited.drop_duplicates()
    traffic = (adsb.groupby(["cell", "slot", "icao"])["is_low"]
               .agg(readings="size", low="sum").reset_index()
               .rename(columns={"icao": "other"}))
    pairs = visited.merge(traffic, on=["cell", "slot"])
    pairs = pairs[pairs["icao"] != pairs["other"]]
    pairs = pairs.groupby(["event", "other"])[["readings", "low"]].sum()
    pairs = pairs[pairs["readings"] >= MIN_POINTS]
    pairs["affected"] = pairs["low"] >= MIN_POINTS
    counts = pairs.groupby("event")["affected"].agg(others="size", affected_others="sum")
    events = events.join(counts)
    events[["others", "affected_others"]] = (
        events[["others", "affected_others"]].fillna(0).astype(int))
    return events


def apply_rule(events):
    """Return "shared", "single" or "unclear" for each event."""
    share = events["affected_others"] / events["others"].clip(lower=1)
    shared = (events["affected_others"] >= MIN_AFFECTED_OTHERS) & (share >= SHARED_SHARE)
    single = (events["others"] >= MIN_OTHERS_SINGLE) & (share <= SINGLE_SHARE)
    return np.select([shared, single], ["shared", "single"], "unclear")


def classify(points):
    """Full pipeline: stage 1 points in, one classified row per event out."""
    adsb = add_slots(prepare_points(points))
    low, events = find_events(adsb)
    events = count_others(adsb, low, events)
    events["label"] = apply_rule(events)
    return events


def draw_png(events, box, date, out):
    figure, (axis, hours) = plt.subplots(
        2, 1, figsize=(11, 10), dpi=130, height_ratios=[4, 1], layout="constrained")
    draw_base(axis, box)
    by_hour = events.groupby([events["start"].dt.hour, "label"]).size().unstack(fill_value=0)
    by_hour = by_hour.reindex(index=range(24), columns=list(STYLES), fill_value=0)
    base = np.zeros(24)
    for label, (colour, marker, text) in STYLES.items():
        part = events[events["label"] == label]
        axis.scatter(part["lon"], part["lat"], s=34, c=colour, marker=marker, linewidths=0.6,
                     edgecolors="white", zorder=3.5, label=f"{text} ({len(part)})")
        hours.bar(range(24), by_hour[label], bottom=base, color=colour, width=0.8,
                  edgecolor="white", linewidth=0.8)
        base += by_hour[label].to_numpy()
    axis.set_title(f"Low-NIC events, {date} UTC", loc="left", fontsize=12)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False,
                title="One mark = one aircraft event", alignment="left")
    hours.set_title("Events by starting hour (UTC)", loc="left", fontsize=10)
    hours.set_xticks(range(0, 24, 3))
    hours.spines[["top", "right"]].set_visible(False)
    figure.supxlabel(f"{WARNING} {CREDIT}", fontsize=8, color="#555555")
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


def draw_html(events, box, date, out):
    south, north, west, east = box
    page = folium.Map(tiles=None)
    page.fit_bounds([[south, west], [north, east]])
    page.get_root().header.add_child(folium.Element(
        "<style>.leaflet-container{background:#e9eef2 !important}</style>"))
    folium.GeoJson(
        json.loads(BORDERS_FILE.read_text(encoding="utf-8")),
        control=False, interactive=False,
        style_function=lambda _: {"fillColor": "#f4f4f2", "fillOpacity": 1,
                                  "color": "#6f6f6f", "weight": 1}).add_to(page)
    for label, (colour, _, text) in STYLES.items():
        part = events[events["label"] == label]
        layer = folium.FeatureGroup(
            name=f'<span style="color:{colour}">&#9679;</span> {text} ({len(part)})')
        for row in part.itertuples():
            folium.CircleMarker(
                (row.lat, row.lon), radius=5, color="white", weight=1, fill=True,
                fill_color=colour, fill_opacity=0.9,
                tooltip=(f"<b>{label}</b><br>{row.start:%H:%M}-{row.end:%H:%M} UTC<br>"
                         f"{row.affected_others} of {row.others} other aircraft nearby "
                         "also had low NIC")).add_to(layer)
        layer.add_to(page)
    folium.LayerControl(collapsed=False).add_to(page)
    page.get_root().html.add_child(folium.Element(
        '<div style="position:fixed;bottom:24px;left:12px;z-index:1000;background:#fff;'
        'color:#222;padding:8px 12px;border:1px solid #bbb;border-radius:6px;'
        f'font:13px/1.5 sans-serif;max-width:320px"><b>Low-NIC events, {date} UTC</b><br>'
        f'{WARNING}<br>{CREDIT}</div>'))
    page.save(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", default="2026-12-23", help="YYYY-MM-DD (UTC)")
    parser.add_argument("--region", default="baltic", choices=REGIONS)
    parser.add_argument("--out-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()

    name = f"{args.region}_{args.date}"
    events = classify(pd.read_parquet(Path("data") / f"{name}.parquet"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{name}_events"
    draw_png(events, REGIONS[args.region], args.date, f"{out}.png")
    draw_html(events, REGIONS[args.region], args.date, f"{out}.html")
    # Aircraft addresses are left out: the question is where, not who.
    table = events.drop(columns="icao").sort_values("start")
    table["start"] = table["start"].dt.floor("s")
    table["end"] = table["end"].dt.floor("s")
    table.to_csv(f"{out}.csv", index=False, float_format="%.3f")
    print(f"{len(events)} events from {events['icao'].nunique()} aircraft")
    print(events["label"].value_counts().to_string())
    print(f"Saved {name}_events.html, .png and .csv in {args.out_dir}")


if __name__ == "__main__":
    main()
