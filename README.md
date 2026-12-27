# GPS Jammer Hunter

An open source tool that looks for GPS/GNSS interference in public ADS-B
aircraft data, and aims to estimate the likely area of the source.

**Status: early work in progress.** There are no results yet. So far the
repository only holds a script that checks the input data.

## Idea

Aircraft broadcast how much they trust their own position, as NIC (integrity)
and NACp (accuracy). When these values drop for many aircraft in the same area
at the same time, GPS jamming is one possible cause. When they drop for a single
aircraft, a faulty device is more likely.

## Roadmap

- [ ] 1. Interference map: share of aircraft with low NIC per map cell, one region, one day
- [ ] 2. Event detection: separate jamming from single aircraft faults
- [ ] 3. Source area estimate: radio horizon, least squares, terrain
- [ ] 4. 3D map with a time slider

## Run the data check

Needs Python 3 and no extra packages. It downloads about 300 MB by default and
saves nothing to disk.

```
python scripts/check_nic_nacp.py --date 2026-12-23 --max-mb 300
```

## Limits

- Low NIC does not prove jamming. Aircraft faults and gaps in receiver coverage
  can look similar.
- Any source estimate will be an area with uncertainty, not an exact point.
- The method is not new. It builds on published research, including "Jammer on
  the Horizon" (Schäfer et al.) and work by the Stanford GPS Lab (Liu et al., 2022).

## Data and license

Aircraft data comes from [adsb.lol](https://adsb.lol) and is available under the
[Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
Data files are not stored in this repository.
