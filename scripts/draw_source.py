"""Stage 3 maps: where the 90% areas of many time windows agree."""
import json
import textwrap

import folium
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

from build_map import BORDERS_FILE, CREDIT, draw_base

# (upper limit in percent of the windows, colour): one hue, light to dark
STEPS = [(25, "#fde8d7"), (50, "#f9c39a"), (75, "#ef9150"), (90, "#c95a1c"), (100, "#7d2f08")]
WARNING = ("Estimate under the assumption of ONE jammer. An area, not a point. "
           "Not confirmed by any other source.")
TERRAIN_CREDIT = ("Terrain: produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and "
                  "© Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by "
                  "the European Union and ESA; all rights reserved.")


def colour_for(percent):
    return next(colour for limit, colour in STEPS if percent <= limit)


def step_labels():
    lower, labels = 0, []
    for upper, colour in STEPS:
        labels.append((colour, f"{lower}-{upper}%"))
        lower = upper
    return labels


def cell_size(lat, lon):
    """Height and width of the grid cells in degrees."""
    return np.diff(np.unique(lat)).min(), np.diff(np.unique(lon)).min()


def draw_png(lat, lon, percent, table, box, credit, out):
    figure, (axis, sizes) = plt.subplots(
        2, 1, figsize=(10, 10), dpi=130, height_ratios=[4, 1], layout="constrained")
    draw_base(axis, box)
    high, wide = cell_size(lat, lon)
    for a, b, value in zip(lat, lon, percent):
        if value > 0:
            axis.add_patch(Rectangle((b - wide / 2, a - high / 2), wide, high, linewidth=0,
                                     facecolor=colour_for(value), alpha=0.85, zorder=2))
    axis.scatter(table["least_squares_lon"], table["least_squares_lat"], s=36, c="#1c1c1c",
                 edgecolors="white", linewidths=1, zorder=5)
    handles = [Patch(color=colour, label=label) for colour, label in step_labels()]
    handles.append(plt.Line2D([], [], marker="o", color="none", markerfacecolor="#1c1c1c",
                              markeredgecolor="white", markersize=7,
                              label="best point of one window\n(least squares)"))
    axis.legend(handles=handles, title="Share of time windows whose\n90% area covers the place",
                loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, alignment="left")
    days = table["window"].dt.strftime("%Y-%m-%d")
    axis.set_title(f"Possible source area, {len(table)} three-hour windows, "
                   f"{days.min()} to {days.max()} UTC", loc="left", fontsize=12)
    sizes.scatter(table["window"].dt.tz_localize(None), table["area90_km2"], s=36,
                  c="#c95a1c", edgecolors="white", linewidths=1, zorder=3)
    sizes.set_yscale("log")
    sizes.set_title("Size of the 90% area by start of the window (km², log scale; "
                    "smaller = more certain)", loc="left", fontsize=10)
    sizes.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    sizes.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    sizes.grid(axis="y", color="#e3e3e3", linewidth=0.8)
    sizes.spines[["top", "right"]].set_visible(False)
    figure.supxlabel(f"{WARNING}\n{textwrap.fill(credit, 150)}", fontsize=7, color="#555555")
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


def draw_html(lat, lon, percent, table, box, credit, out):
    south, north, west, east = box
    page = folium.Map(tiles=None)
    page.fit_bounds([[south, west], [north, east]])
    page.get_root().header.add_child(folium.Element(
        "<style>.leaflet-container{background:#e9eef2 !important}</style>"))
    borders = json.loads(BORDERS_FILE.read_text(encoding="utf-8"))
    folium.GeoJson(borders, control=False, interactive=False,
                   style_function=lambda _: {"fillColor": "#f4f4f2", "fillOpacity": 1,
                                             "weight": 0}).add_to(page)
    high, wide = cell_size(lat, lon)
    layer = folium.FeatureGroup(name="Agreement of the 90% areas")
    for a, b, value in zip(lat, lon, percent):
        if value > 0:
            folium.Rectangle(
                [[a - high / 2, b - wide / 2], [a + high / 2, b + wide / 2]], weight=0,
                fill=True, fill_color=colour_for(value), fill_opacity=0.8,
                tooltip=f"in the 90% area of {value:.0f}% of the windows").add_to(layer)
    layer.add_to(page)
    folium.GeoJson(borders, control=False, interactive=False,
                   style_function=lambda _: {"fill": False, "color": "#6f6f6f",
                                             "weight": 1}).add_to(page)
    points = folium.FeatureGroup(name="Best point of each window")
    for row in table.itertuples():
        folium.CircleMarker(
            (row.least_squares_lat, row.least_squares_lon), radius=5, color="white",
            weight=1, fill=True, fill_color="#1c1c1c", fill_opacity=0.9,
            tooltip=(f"<b>{row.window:%Y-%m-%d %H:%M} UTC, three hours</b><br>"
                     f"90% area: {row.area90_km2:,.0f} km²<br>"
                     f"{row.affected} of {row.aircraft} aircraft affected")).add_to(points)
    points.add_to(page)
    folium.LayerControl(collapsed=False).add_to(page)
    swatches = "".join(
        f'<div><span style="display:inline-block;width:14px;height:14px;margin-right:6px;'
        f'vertical-align:middle;background:{colour}"></span>{label}</div>'
        for colour, label in step_labels())
    page.get_root().html.add_child(folium.Element(
        '<div style="position:fixed;bottom:24px;left:12px;z-index:1000;background:#fff;'
        'color:#222;padding:8px 12px;border:1px solid #bbb;border-radius:6px;'
        'font:13px/1.5 sans-serif;max-width:300px"><b>Possible source area</b><br>'
        f'Share of time windows whose 90% area covers the place{swatches}'
        f'<div style="margin-top:6px">{WARNING}</div>'
        f'<div style="color:#555;font-size:11px">{credit}</div></div>'))
    page.save(out)
