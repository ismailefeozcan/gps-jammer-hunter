"""Stage 3: can an antenna on the ground see an aircraft? With and without hills.

Radio waves at GPS frequencies travel almost in straight lines, so a jammer only
reaches aircraft above its horizon. The air bends the waves down a little. The
usual way to include this is to pretend that the Earth is 4/3 as large.

  flat_clearance     only the curve of the Earth
  Terrain.clearance  the curve of the Earth and the hills on the way

Both return the height of the aircraft above the lowest visible height, in
metres. Positive means visible.

Usage (downloads the elevation data once, needed for the terrain option):
    python scripts/terrain.py --region baltic_wide

Data: Copernicus DEM GLO-90, see README for the notice.
"""
import argparse
import math
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from check_nic_nacp import REGIONS

EARTH_M = 6371000.0
BENT_EARTH_M = EARTH_M * 4 / 3
# Metres and metres: the horizon is sqrt(2 * R * h) away.
CELLS_LAT, CELLS_LON = 100, 50   # grid cells per degree, about 1 km each
AZIMUTHS = 72                    # one terrain profile every 5 degrees
# The first 2 km are left out: we do not know the exact spot of an antenna, and a
# neighbouring grid cell would block it by accident.
RANGES_M = np.r_[np.arange(2, 60, 2), np.arange(60, 150, 5), np.arange(150, 401, 25)] * 1000.0
TILE = ("https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_{ns}{lat:02d}_00_"
        "{ew}{lon:03d}_00_DEM/Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif")


def distance_bearing(lat1, lon1, lat2, lon2):
    """Great circle distance in metres and direction in radians, from 1 to 2."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlon = lon2 - lon1
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2)
    bearing = np.arctan2(np.sin(dlon) * np.cos(lat2),
                         np.cos(lat1) * np.sin(lat2)
                         - np.sin(lat1) * np.cos(lat2) * np.cos(dlon))
    return 2 * EARTH_M * np.arcsin(np.sqrt(a)), bearing % (2 * np.pi)


def flat_clearance(distance_m, altitude_m, antenna_m):
    """Height above the horizon of an antenna on a smooth Earth."""
    beyond = np.maximum(distance_m - math.sqrt(2 * BENT_EARTH_M * antenna_m), 0)
    return altitude_m - beyond ** 2 / (2 * BENT_EARTH_M)


class Terrain:
    """Highest ground in each ~1 km cell. Places without data count as sea level."""

    def __init__(self, heights, south, west):
        self.heights, self.south, self.west = heights, south, west

    @classmethod
    def load(cls, path):
        with np.load(path) as saved:
            return cls(saved["heights"].astype("float32"), float(saved["south"]),
                       float(saved["west"]))

    def height(self, lat, lon):
        row = np.floor((lat - self.south) * CELLS_LAT).astype(int)
        column = np.floor((lon - self.west) * CELLS_LON).astype(int)
        inside = ((row >= 0) & (row < self.heights.shape[0])
                  & (column >= 0) & (column < self.heights.shape[1]))
        found = self.heights[np.clip(row, 0, self.heights.shape[0] - 1),
                             np.clip(column, 0, self.heights.shape[1] - 1)]
        return np.where(inside, found, 0.0)

    def skyline(self, lat, lon, antenna_m):
        """Steepest slope that the ground reaches, per place, direction and range.

        Slopes are measured from the antenna top. The value at a range is the
        steepest one up to there, because one near hill blocks everything behind.
        """
        lat, lon = np.atleast_1d(lat)[:, None, None], np.atleast_1d(lon)[:, None, None]
        top = self.height(lat, lon) + antenna_m
        azimuth = (np.arange(AZIMUTHS) * 2 * np.pi / AZIMUTHS)[None, :, None]
        angle = RANGES_M[None, None, :] / EARTH_M
        lat_r, lon_r = np.radians(lat), np.radians(lon)
        there = np.arcsin(np.sin(lat_r) * np.cos(angle)
                          + np.cos(lat_r) * np.sin(angle) * np.cos(azimuth))
        lon_there = lon_r + np.arctan2(np.sin(azimuth) * np.sin(angle) * np.cos(lat_r),
                                       np.cos(angle) - np.sin(lat_r) * np.sin(there))
        ground = self.height(np.degrees(there), np.degrees(lon_there))
        slope = (ground - top) / RANGES_M - RANGES_M / (2 * BENT_EARTH_M)
        return top[:, 0, 0], np.maximum.accumulate(slope, axis=2).astype("float32")

    def clearance(self, lat, lon, antenna_m, distance_m, bearing, altitude_m):
        """Rows are antenna places, columns are aircraft."""
        top, steepest = self.skyline(lat, lon, antenna_m)
        direction = np.rint(bearing * AZIMUTHS / (2 * np.pi)).astype(int) % AZIMUTHS
        step = np.searchsorted(RANGES_M, distance_m, side="right") - 1
        rows = np.arange(len(top))[:, None]
        blocked = steepest[rows, direction, np.maximum(step, 0)]
        lowest = top[:, None] + distance_m * (blocked + distance_m / (2 * BENT_EARTH_M))
        # Past the skyline point the free path keeps its slope, so "lowest" also
        # contains the normal horizon of a smooth Earth.
        return np.where(step < 0, altitude_m - top[:, None], altitude_m - lowest)


def read_tile(corner):
    """Download one 1 x 1 degree tile and keep the highest value per grid cell."""
    from rasterio.io import MemoryFile  # only needed for the download
    lat, lon = corner
    url = TILE.format(ns="N" if lat >= 0 else "S", lat=abs(lat),
                      ew="E" if lon >= 0 else "W", lon=abs(lon))
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
    except urllib.error.HTTPError as error:
        if error.code == 404:   # tiles that are only sea do not exist
            return corner, None
        raise
    with MemoryFile(data) as memory, memory.open() as tile:
        values = tile.read(1)
    rows = np.arange(values.shape[0]) * CELLS_LAT // values.shape[0]
    columns = np.arange(values.shape[1]) * CELLS_LON // values.shape[1]
    small = np.full((CELLS_LAT, CELLS_LON), -np.inf, "float32")
    np.maximum.at(small, (rows[:, None], columns[None, :]), values)
    return corner, small[::-1]   # tiles start in the north, our grid in the south


def download(box, out):
    south, north, west, east = (int(value) for value in box)
    corners = [(lat, lon) for lat in range(south, north) for lon in range(west, east)]
    heights = np.zeros(((north - south) * CELLS_LAT, (east - west) * CELLS_LON), "float32")
    found = 0
    with ThreadPoolExecutor(6) as pool:
        for (lat, lon), tile in pool.map(read_tile, corners):
            if tile is not None:
                row, column = (lat - south) * CELLS_LAT, (lon - west) * CELLS_LON
                heights[row:row + CELLS_LAT, column:column + CELLS_LON] = tile
                found += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, heights=np.rint(heights).astype("int16"), south=south, west=west)
    print(f"{found} of {len(corners)} tiles exist (the others are sea), "
          f"highest point {heights.max():.0f} m, saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--region", default="baltic_wide", choices=REGIONS)
    args = parser.parse_args()
    download(REGIONS[args.region], Path("data") / f"terrain_{args.region}.npz")


if __name__ == "__main__":
    main()
