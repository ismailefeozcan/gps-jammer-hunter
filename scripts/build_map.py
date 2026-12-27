"""Stage 1, step 2: share of aircraft with low NIC in each map cell.

Reads the Parquet file made by extract_region.py and writes three files:
an interactive HTML map, a PNG picture and a CSV table with the numbers.

Usage:
    python scripts/build_map.py --date 2026-12-23

Data: adsb.lol, Open Database License (ODbL) 1.0.
Borders: Natural Earth (public domain).
"""
import argparse
import json
import math
from pathlib import Path

import folium
import h3
import matplotlib
import pandas as pd

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon

from check_nic_nacp import REGIONS
from extract_region import NORMAL_NIC

H3_RESOLUTION = 4   # hexagons about 41 km across in this region
MIN_POINTS = 2      # one odd reading is not enough to call an aircraft affected
MIN_AIRCRAFT = 5    # below this a percentage means very little, so no colour

# (upper limit in percent, colour): one hue, light to dark
COLOURS = [(5, "#fde8d7"), (15, "#f9c39a"), (30, "#ef9150"), (50, "#c95a1c"),
           (100, "#7d2f08")]
NO_DATA_COLOUR = "#d4d4d4"
BORDERS_FILE = Path(__file__).parent.parent / "assets" / "borders.geojson"
LOST_LABEL = "most aircraft: MLAT position only"
CREDIT = "Aircraft data: adsb.lol (ODbL 1.0). Borders: Natural Earth."


# Labels for the PNG, chosen by hand: (name, lon, lat)
PLACE_LABELS = [("Sweden", 15.4, 58.3), ("Estonia", 25.6, 58.7), ("Latvia", 25.3, 56.9),
                ("Lithuania", 23.9, 55.5), ("Kaliningrad", 21.3, 54.65),
                ("Poland", 18.0, 53.6), ("Belarus", 27.5, 53.6), ("Russia", 29.1, 57.2)]


def wilson_interval(affected, total, z=1.96):
    """95% range for a share. It is wide when there are few aircraft."""
    share = affected / total
    centre = share + z * z / (2 * total)
    margin = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale)


def prepare_points(points):
    """Keep airborne points of aircraft that worked normally at least once.

    - On the ground, buildings and terrain also lower the quality.
    - Aircraft with no normal NIC all day are more likely faulty or old.
    """
    usable = points[~points["on_ground"] & (points["normal_points_day"] > 0)].copy()
    usable["cell"] = [h3.latlng_to_cell(lat, lon, H3_RESOLUTION)
                      for lat, lon in zip(usable["lat"], usable["lon"])]
    # MLAT positions are computed by ground receivers. Their nic is always 0,
    # which is a placeholder and not a measurement.
    usable["is_adsb"] = usable["source"].astype(str).str.startswith("adsb")
    usable["is_mlat"] = usable["source"].astype(str) == "mlat"
    usable["is_low"] = usable["is_adsb"] & (usable["nic"] < NORMAL_NIC).fillna(False)
    return usable


def count_cells(points):
    """One row per cell: how many aircraft were seen and how many had low NIC."""
    usable = prepare_points(points)
    # Count aircraft, not points: one slow aircraft must not dominate a cell.
    per_aircraft = usable.groupby(["cell", "icao"]).agg(
        adsb=("is_adsb", "sum"), mlat=("is_mlat", "sum"), low=("is_low", "sum"))
    per_aircraft["seen"] = per_aircraft["adsb"] >= MIN_POINTS
    per_aircraft["affected"] = per_aircraft["low"] >= MIN_POINTS
    per_aircraft["mlat_only"] = ((per_aircraft["adsb"] == 0)
                                 & (per_aircraft["mlat"] >= MIN_POINTS))
    cells = per_aircraft.groupby("cell")[["seen", "affected", "mlat_only"]].sum()
    cells = cells.rename(columns={"seen": "aircraft"}).reset_index()
    cells = cells[(cells["aircraft"] > 0) | (cells["mlat_only"] > 0)]

    cells["low_nic_percent"] = float("nan")
    cells["range_low"] = float("nan")
    cells["range_high"] = float("nan")
    for i, row in cells.iterrows():
        if row["aircraft"] >= MIN_AIRCRAFT:
            low, high = wilson_interval(row["affected"], row["aircraft"])
            cells.loc[i, "low_nic_percent"] = 100 * row["affected"] / row["aircraft"]
            cells.loc[i, "range_low"] = 100 * low
            cells.loc[i, "range_high"] = 100 * high
    return cells.round(1).reset_index(drop=True)


def colour_for(percent):
    if pd.isna(percent):
        return NO_DATA_COLOUR
    return next(colour for limit, colour in COLOURS if percent <= limit)


def position_mostly_lost(row):
    """True if most aircraft here did not report a position of their own.

    They were located by ground receivers only (MLAT), although the same
    aircraft reported normal positions elsewhere that day. The low NIC share
    cannot include them, so it may hide the worst cells.
    """
    return row.mlat_only >= MIN_AIRCRAFT and row.mlat_only > row.aircraft


def legend_labels():
    lower, labels = 0, []
    for upper, colour in COLOURS:
        labels.append((colour, f"{lower}-{upper}%"))
        lower = upper
    return labels + [(NO_DATA_COLOUR, f"fewer than {MIN_AIRCRAFT} aircraft")]


def draw_html(cells, box, title, out):
    south, north, west, east = box
    page = folium.Map(tiles=None)
    page.fit_bounds([[south, west], [north, east]])
    borders = json.loads(BORDERS_FILE.read_text(encoding="utf-8"))
    folium.GeoJson(
        borders, name="Land",
        control=False, interactive=False,
        style_function=lambda _: {"fillColor": "#f4f4f2", "fillOpacity": 1,
                                  "weight": 0}).add_to(page)
    features = []
    # Outlined cells go last, so that neighbours do not cover their edges.
    for row in sorted(cells.itertuples(), key=position_mostly_lost):
        ring = [(lon, lat) for lat, lon in h3.cell_to_boundary(row.cell)]
        if pd.isna(row.low_nic_percent):
            share = "not enough aircraft"
        else:
            share = (f"{row.low_nic_percent:.0f}% "
                     f"(95% range {row.range_low:.0f}-{row.range_high:.0f}%)")
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]},
            "properties": {"colour": colour_for(row.low_nic_percent), "share": share,
                           "outline": "#111111" if position_mostly_lost(row) else "#ffffff",
                           "count": f"{row.affected} of {row.aircraft}",
                           "mlat_only": int(row.mlat_only)}})
    folium.GeoJson(
        {"type": "FeatureCollection", "features": features}, name="Low NIC share",
        style_function=lambda f: {"fillColor": f["properties"]["colour"],
                                  "fillOpacity": 0.8,
                                  "color": f["properties"]["outline"],
                                  "weight": 1.5},
        highlight_function=lambda _: {"color": "#222222", "weight": 2},
        tooltip=folium.GeoJsonTooltip(
            fields=["share", "count", "mlat_only"],
            aliases=["Low NIC share", "Aircraft with low NIC",
                     "Aircraft without their own position (MLAT only)"]),
    ).add_to(page)
    # Border lines on top of the hexagons, so the map stays readable.
    folium.GeoJson(
        borders, name="Borders", control=False, interactive=False,
        style_function=lambda _: {"fill": False, "color": "#6f6f6f",
                                  "weight": 1}).add_to(page)
    page.get_root().header.add_child(folium.Element(
        "<style>.leaflet-container{background:#e9eef2 !important}</style>"))
    swatches = "".join(
        f'<div><span style="display:inline-block;width:14px;height:14px;'
        f'margin-right:6px;vertical-align:middle;background:{colour}"></span>{label}</div>'
        for colour, label in legend_labels())
    page.get_root().html.add_child(folium.Element(
        '<div style="position:fixed;top:12px;right:12px;z-index:1000;background:#fff;'
        'color:#222;padding:10px 12px;border:1px solid #bbb;border-radius:6px;'
        f'font:13px/1.6 sans-serif;max-width:240px"><b>{title}</b>{swatches}'
        '<div><span style="display:inline-block;width:11px;height:11px;margin-right:6px;'
        f'vertical-align:middle;border:1.5px solid #111"></span>{LOST_LABEL}</div>'
        '<div style="color:#555;margin-top:6px">Low NIC can have other causes than '
        f'jamming.<br>{CREDIT}</div></div>'))
    page.save(out)


def draw_base(axis, box):
    """Land, borders, place names and limits: the same for every PNG map."""
    south, north, west, east = box
    axis.set_facecolor("#e9eef2")
    shapes = json.loads(BORDERS_FILE.read_text(encoding="utf-8"))["features"]
    for shape in shapes:
        geometry = shape["geometry"]
        polygons = geometry["coordinates"]
        if geometry["type"] == "Polygon":
            polygons = [polygons]
        for polygon in polygons:
            axis.add_patch(Polygon(polygon[0], facecolor="#f4f4f2", edgecolor="none"))
            axis.add_patch(Polygon(polygon[0], fill=False, edgecolor="#6f6f6f",
                                   linewidth=0.8, zorder=3))
    axis.set_xlim(west, east)
    axis.set_ylim(south, north)
    # One degree of longitude is shorter than one of latitude this far north.
    axis.set_aspect(1 / math.cos(math.radians((south + north) / 2)))
    axis.set_xlabel("Longitude (degrees east)")
    axis.set_ylabel("Latitude (degrees north)")
    for place, lon, lat in PLACE_LABELS:
        if west < lon < east and south < lat < north:
            axis.text(lon, lat, place, ha="center", fontsize=9, color="#222222", zorder=4,
                      bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none",
                            "pad": 1.5})


def draw_png(cells, box, title, out):
    figure, axis = plt.subplots(figsize=(11, 8), dpi=130)
    draw_base(axis, box)
    for row in cells.itertuples():
        ring = [(lon, lat) for lat, lon in h3.cell_to_boundary(row.cell)]
        lost = position_mostly_lost(row)
        axis.add_patch(Polygon(ring, facecolor=colour_for(row.low_nic_percent),
                               edgecolor="#111111" if lost else "white",
                               linewidth=1.4 if lost else 0.8, zorder=2.5 if lost else 2))
    axis.set_title(title, loc="left", fontsize=12)
    handles = [Patch(color=colour, label=label) for colour, label in legend_labels()]
    handles.append(Patch(facecolor="white", edgecolor="#111111", label=LOST_LABEL))
    axis.legend(handles=handles,
                title="Aircraft with low NIC", loc="upper left",
                bbox_to_anchor=(1.01, 1), frameon=False, alignment="left")
    axis.annotate(CREDIT, (0, -0.09), xycoords="axes fraction", fontsize=8,
                  color="#555555")
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", default="2026-12-23", help="YYYY-MM-DD (UTC)")
    parser.add_argument("--region", default="baltic", choices=REGIONS)
    parser.add_argument("--start-hour", type=int, default=0, help="first hour, UTC")
    parser.add_argument("--end-hour", type=int, default=24, help="end hour, not included")
    parser.add_argument("--out-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()

    name = f"{args.region}_{args.date}"
    points = pd.read_parquet(Path("data") / f"{name}.parquet")
    hours = points["time"].dt.hour
    points = points[(hours >= args.start_hour) & (hours < args.end_hour)]
    cells = count_cells(points)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    title = f"Share of aircraft with low NIC (below {NORMAL_NIC}), {args.date} {args.start_hour}-{args.end_hour} UTC"
    draw_html(cells, REGIONS[args.region], title, args.out_dir / f"{name}.html")
    draw_png(cells, REGIONS[args.region], title, args.out_dir / f"{name}.png")
    cells.to_csv(args.out_dir / f"{name}.csv", index=False)

    airborne = points[~points["on_ground"]]
    never_normal = airborne[airborne["normal_points_day"] == 0]["icao"].nunique()
    enough = cells.dropna(subset=["low_nic_percent"])
    print(f"Airborne aircraft: {airborne['icao'].nunique()}, left out because they "
          f"never had normal NIC that day: {never_normal}")
    print(f"Cells: {len(cells)}, with at least {MIN_AIRCRAFT} aircraft: {len(enough)}")
    lost = sum(position_mostly_lost(row) for row in cells.itertuples())
    print(f"Cells where most aircraft sent no position (MLAT only): {lost}")
    print("Cells with the highest share:")
    print(enough.nlargest(10, "low_nic_percent").to_string(index=False))
    print(f"Saved {name}.html, .png and .csv in {args.out_dir}")


if __name__ == "__main__":
    main()
