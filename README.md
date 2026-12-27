# GPS Jammer Hunter

An open source tool that looks for GPS/GNSS interference in public ADS-B
aircraft data, and aims to estimate the likely area of the source.

**Status: stage 1 of 4 is done.** The tool can draw an interference map for one
region and one day. It does not separate jamming from other causes yet, and it
does not estimate a source.

![Share of aircraft with low NIC over the Baltic region](docs/baltic_2026-12-23.png)

*Baltic region, 23 December 2026 (UTC). Darker means that a larger share of
aircraft reported low NIC. Download the
[interactive version](docs/baltic_2026-12-23.html) and open it in a browser to see
the numbers for each cell, or read the [table](docs/baltic_2026-12-23.csv).*

## Idea

Aircraft broadcast how much they trust their own position, as NIC (integrity)
and NACp (accuracy). When these values drop for many aircraft in the same area
at the same time, GPS jamming is one possible cause. When they drop for a single
aircraft, a faulty device is more likely.

## Roadmap

- [x] 1. Interference map: share of aircraft with low NIC per map cell, one region, one day
- [ ] 2. Event detection: separate jamming from single aircraft faults
- [ ] 3. Source area estimate: radio horizon, least squares, terrain
- [ ] 4. 3D map with a time slider

## Run it

Needs Python 3.11 or newer.

```
pip install -r requirements.txt
python scripts/extract_region.py --date 2026-12-23
python scripts/build_map.py --date 2026-12-23
```

The first script streams about 2.5 GB, but saves only the points inside the
region: 4 MB for this day. The second script writes the HTML map, the picture and
the table to `docs/`. Run the tests with `python -m pytest`.

`scripts/check_nic_nacp.py` is a smaller script that only checks whether a day
contains NIC and NACp.

## How the map is made

1. Keep airborne points inside the region that carry a NIC value.
2. Use only positions sent by the aircraft (ADS-B). Positions computed by ground
   receivers (MLAT) always have `nic` = 0 in this data, which is a placeholder.
3. Leave out aircraft that never had a normal NIC anywhere in the world that day.
   They probably have old or faulty equipment.
4. Divide the region into H3 hexagons (resolution 4, about 45 km across).
5. In each cell, count an aircraft as affected if it has at least two readings with
   NIC below 7. NIC 7 means the position is contained within 0.2 nautical miles,
   and it is the level required in normal operation (see Liu et al., 2022).
6. Show affected aircraft / all aircraft. Cells with fewer than 5 aircraft stay grey.
   The interactive map also gives a 95% range (Wilson interval).

## What this day shows

- 864 airborne aircraft were seen, and 19 were left out in step 3.
- Of 348 cells with enough aircraft, 35 have a share of 30% or more. Most of them
  are around Kaliningrad, at the Polish-Lithuanian border and near the Gulf of Finland.
- West of 17°E the typical (median) share is 3%, so the high values are regional.
- In the 98 cells with a black outline, most aircraft were located only by MLAT,
  although the same aircraft reported normal positions elsewhere that day. Losing GPS
  is a likely reason, but this is not proven. The percentage cannot include these
  aircraft, so it probably **understates** the problem there.

## Limits

- Low NIC does not prove jamming. Aircraft faults and gaps in receiver coverage
  can look similar.
- The result is one day added together. A short event and an all-day event can look
  the same.
- The cut-offs matter. With one low reading instead of two, 157 cells reach more than
  15%. With three it is 56, and with the chosen two it is 96.
- Many cells have few aircraft, so their percentages are uncertain. Grey or empty
  cells mean missing data, not a clean signal.
- Spoofed aircraft may report a wrong position, and would then be counted in the wrong cell.
- Dark cells show where aircraft were affected, not where a jammer is.
- Any source estimate will be an area with uncertainty, not an exact point.
- The method is not new. It builds on published research, including "Jammer on
  the Horizon" (Schäfer et al.) and work by the Stanford GPS Lab (Liu et al., 2022).

## Data and license

Aircraft data comes from [adsb.lol](https://adsb.lol) and is available under the
[Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
Data files are not stored in this repository.
The tables and maps in `docs/` are derived from it and are shared under the same license.
Borders are from [Natural Earth](https://www.naturalearthdata.com/) (public domain).
