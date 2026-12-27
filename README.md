# GPS Jammer Hunter

An open source tool that looks for GPS/GNSS interference in public ADS-B
aircraft data, and aims to estimate the likely area of the source.

**Status: stages 1 and 2 of 4 are done.** The tool draws an interference map for
one region and one day, and separates events shared by many aircraft from events
of a single aircraft. It does not estimate a source yet.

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
- [x] 2. Event detection: separate jamming from single aircraft faults
- [ ] 3. Source area estimate: radio horizon, least squares, terrain
- [ ] 4. 3D map with a time slider

## Run it

Needs Python 3.11 or newer.

```
pip install -r requirements.txt
python scripts/extract_region.py --date 2026-12-23
python scripts/build_map.py --date 2026-12-23
python scripts/classify_events.py --date 2026-12-23
```

The first script streams about 2.5 GB, but saves only the points inside the
region: 4 MB for this day. The second script writes the HTML map, the picture and
the table to `docs/`. The third does the same for the events of stage 2. Run the
tests with `python -m pytest`.

`scripts/check_nic_nacp.py` is a smaller script that only checks whether a day
contains NIC and NACp.

## Stage 1: how the map is made

1. Keep airborne points inside the region that carry a NIC value.
2. Use only positions sent by the aircraft (ADS-B). Positions computed by ground
   receivers (MLAT) always have `nic` = 0 in this data, which is a placeholder.
3. Leave out aircraft that never had a normal NIC anywhere in the world that day,
   because we cannot tell what is normal for them. Some send only low values (old or
   faulty equipment is likely). Others never sent a position of their own here and
   were seen by MLAT only.
4. Divide the region into H3 hexagons (resolution 4, about 41 km across here).
5. In each cell, count an aircraft as affected if it has at least two readings with
   NIC below 7. NIC 7 means the position is contained within 0.2 nautical miles,
   and it is the level required in normal operation (see Liu et al., 2022).
6. Show affected aircraft / all aircraft. Cells with fewer than 5 aircraft stay grey.
   The interactive map also gives a 95% range (Wilson interval).

## What this day shows

- 864 airborne aircraft were seen, and 19 were left out in step 3. Of these, 15
  were seen by MLAT only.
- Of 348 cells with enough aircraft, 35 have a share of 30% or more. Most of them
  are around Kaliningrad, at the Polish-Lithuanian border and near the Gulf of Finland.
- West of 17°E the typical (median) share is 3%, so the high values are regional.
- In the 98 cells with a black outline, most aircraft were located only by MLAT,
  although the same aircraft reported normal positions elsewhere that day. Losing GPS
  is a likely reason, but this is not proven. The percentage cannot include these
  aircraft, so it probably **understates** the problem there.

## Stage 2: interference or a single aircraft?

![Low-NIC events by type](docs/baltic_2026-12-23_events.png)

An event is one aircraft reporting low NIC at least twice, with no gap above 10
minutes. For each event, `classify_events.py` looks at the other aircraft in the same
half hour and at most two hexagons away (an area about 200 km across):

| Answer | Rule | Meaning |
|---|---|---|
| shared | at least 2 others, and at least 30% of them, also have low NIC | interference is a likely cause |
| single | at least 5 others, and at most 10% of them have low NIC | the cause travels with the aircraft |
| unclear | anything else | too little evidence |

"Single" does not always mean a faulty device. In the German data many such events
are flights that arrive early in the morning. One possible reason is that their GPS was
disturbed far away and had not recovered yet. This was not checked.

On 23 December the Baltic region had 600 events: 237 shared, 61 single and
**302 unclear**. Half of the events cannot be judged, mostly because few other
aircraft were near. ([interactive map](docs/baltic_2026-12-23_events.html),
[table](docs/baltic_2026-12-23_events.csv))

Stage 2 also shows something that the daily map hides. West of 17°E, 29 of the 45
shared events started between 19:00 and 23:00 UTC. The same was true for 52 of 60 on
20 December and 29 of 36 on 22 December. Averaged over the day, this area looked calm.

### Is a trained model better than the rule? No.

There are no public labels for real events, so `evaluate_events.py` builds a test. It
takes real traffic over Germany, where shared low NIC is rare, keeps 10% of the
aircraft to imitate the thin Baltic traffic, and adds imaginary jammers. Models were
trained on 20 December and tested on 22 and 23 December. Every model was set to the same
false alarm rate as the rule.

| Method | Detected, reach 40-250 km | Detected, reach 20-80 km |
|---|---|---|
| **Simple rule** | **83%** | **49%** |
| Logistic regression, same numbers as the rule | 79% | 34% |
| Random forest, same numbers as the rule | 69% | 30% |
| Logistic regression, more numbers | 83% | 36% |
| Random forest, more numbers | 85% | 41% |
| False alarms (rule) | 5.9% | 1.1% |

The best model gains less than 2 points on jammers like those it was trained on, and
loses 8 points on smaller ones. The project therefore keeps the rule.

Read these numbers with care. The jammers are imaginary, so the test shows that the
method works on our simulation, not how often it is right in reality. The search
distance was widened from one to two hexagons after seeing the first results, on the
training day and on the test days, so the rule's score is slightly optimistic. The full
table is in [stage2_test.csv](docs/stage2_test.csv).

### A check on real data

Near a jammer some aircraft should lose GPS completely, and then only MLAT sees them.
The rule does not use this. `check_lost_positions.py` compares the share of MLAT-only
aircraft around each event with the usual share in the same hexagons that day (Baltic,
three days, events with at least 5 other aircraft):

| Answer | Events | MLAT-only during the event | Usual |
|---|---|---|---|
| shared | 549 | 44% | 36% |
| single | 202 | 12% | 22% |
| unclear | 549 | 25% | 29% |

The direction is the same on each of the three days and supports the rule. The
difference is modest, and it is not proof of jamming.

### Comparison with GPSJAM

[GPSJAM](https://gpsjam.org) publishes a daily map on the same hexagons, made from other
receiver networks. For 23 December, 348 cells have at least 5 aircraft in both maps. The
two orders agree fairly well (rank correlation 0.63, and 0.69 and 0.65 on the other two
days). Where this tool finds 15% or more, the typical GPSJAM share is 14%, and elsewhere it
is 2%. In the cells with a black outline it is 17%, which fits the idea that aircraft lose
GPS there. GPSJAM shares are computed here as bad / all aircraft, without the correction
that its own map uses. Its data is not included in this repository.

To repeat the test and the MLAT check, first run `extract_region.py` for 2026-12-20, 2026-12-22 and
2026-12-23, with `--region germany` and with `--region baltic`.

## Limits

- Low NIC does not prove jamming. Aircraft faults and gaps in receiver coverage
  can look similar.
- The result is one day added together. A short event and an all-day event can look
  the same.
- The cut-offs matter. With one low reading instead of two, 157 cells reach more than
  15%. With three it is 56, and with the chosen two it is 96. If low meant NIC below 6
  instead of below 7, 96 would become 54.
- An aircraft usually has only about 3 quality readings in a cell.
- 48 of the coloured cells are cut by the edge of the region, so they are based on
  incomplete data. Events near the edge also have fewer visible neighbours.
- No source that confirms real jamming on this day was used. GPSJAM (see above) reads the
  same kind of signal, so it can confirm the map but not the cause.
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
