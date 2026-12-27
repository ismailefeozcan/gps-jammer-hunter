# GPS Jammer Hunter

An open source tool that looks for GPS/GNSS interference in public ADS-B
aircraft data, and aims to estimate the likely area of the source.

**Status: all four stages are built. The check with a known real source is still missing.** The tool draws an interference map for
one region and one day, separates events shared by many aircraft from events of a
single aircraft, estimates in which area the source could be, and shows the result on a 3D
map with a time slider. The source estimate
is tested on imaginary jammers only. No real position was available to check it.

**[Open the 3D map](https://ismailefeozcan.github.io/gps-jammer-hunter/)** (runs in the browser)

[![3D map with a time slider](docs/demo.gif)](https://ismailefeozcan.github.io/gps-jammer-hunter/)

*20 to 23 December 2026 in three-hour steps. Orange: aircraft with low NIC. Purple: the area where
one jammer could be, according to the model. Grey: the estimate is weak and is not a location.*

![Share of aircraft with low NIC over the Baltic region](docs/baltic_2026-12-23.png)

*Baltic region, 23 December 2026 (UTC). Darker means that a larger share of
aircraft reported low NIC. Download the
[interactive version](docs/baltic_2026-12-23.html) and open it in a browser to see
the numbers for each cell, or read the [table](docs/baltic_2026-12-23.csv).*

## Idea

Aircraft broadcast how much they trust their own position, as NIC (integrity)
and NACp (accuracy). **This tool decides with NIC only.** NACp is saved with the data, but no
map, rule or estimate uses it. When NIC drops for many aircraft in the same area
at the same time, GPS jamming is one possible cause. When it drops for a single
aircraft, a faulty device is more likely.

## Roadmap

- [x] 1. Interference map: share of aircraft with low NIC per map cell, one region, one day
- [x] 2. Event detection: separate jamming from single aircraft faults
- [x] 3. Source area estimate: radio horizon, least squares, terrain
- [x] 4. 3D map with a time slider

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

To map only some hours, add `--start-hour` and `--end-hour` (UTC, the end hour is not included),
for example `python scripts/build_map.py --date 2026-12-23 --start-hour 19 --end-hour 23 --out-dir evening`.
Without `--out-dir` it replaces the full-day map in `docs/`.

Stage 3 needs a wider region (about 14 MB per day) and the terrain (about 1 GB is read,
1 MB is saved):

```
python scripts/extract_region.py --region baltic_wide --date 2026-12-23
python scripts/terrain.py --region baltic_wide
python scripts/locate_source.py --dates 2026-12-23
```

The map below uses four days (`--dates 2026-12-20 2026-12-21 2026-12-22 2026-12-23`). To repeat
the test, also run the first two scripts with `--region germany`, then `evaluate_source.py`.
It takes about 15 minutes.

Stage 4 writes the data of the 3D map, in about 2 minutes on 4 cores. Then open `docs/index.html` in a browser:

```
python scripts/build_viewer.py --dates 2026-12-20 2026-12-21 2026-12-22 2026-12-23
```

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
**302 unclear**. Half of the events cannot be judged. In 136 of them fewer than 5 other
aircraft were near. In the other 166 there were enough aircraft, but the affected share
was in between. ([interactive map](docs/baltic_2026-12-23_events.html),
[table](docs/baltic_2026-12-23_events.csv))

Stage 2 also shows something that the daily map hides. West of 17°E, 29 of the 45
shared events started between 19:00 and 23:00 UTC. The same was true for 52 of 60 on
20 December and 29 of 36 on 22 December. Averaged over the day, this area looked calm.

### Is a trained model better than the rule? Only slightly, and not always.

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

The table is one random run. Repeated with eight random seeds, the random forest with more
numbers beat the rule every time on jammers like those it was trained on, by about 4
points on average. On smaller jammers the result went both ways, from 12 points worse to
8 points better. The project still keeps the rule: it is easier to understand and check,
and a small gain on imaginary jammers may not carry over to real ones.

Read these numbers with care. The jammers are imaginary, so the test shows that the
method works on our simulation, not how often it is right in reality. The search
distance was widened from one to two hexagons after seeing the first results, on the
training day and on the test days, so the rule's score is slightly optimistic. Between
21% and 24% of the simulated events called "single" were really shared. The test traffic is
also denser than the Baltic traffic: with 5% of the aircraft kept instead of 10%, detection
falls to 71% and 39%. The full table is in [stage2_test.csv](docs/stage2_test.csv).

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

This looks like support for the rule, but it is **not**. When "usual" is taken from the same
hours of the other days, the difference for shared events shrinks to 44% against 39%, which
could be chance. On 21 December, a day not used before, even the method above shows no
excess. MLAT-only aircraft therefore neither confirm nor reject the rule.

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

## Stage 3: where could the source be?

![Possible source area](docs/source_kaliningrad_2026-12-20.png)

*Dark places lie inside the 90% area of almost every three-hour window.
[Interactive map](docs/source_kaliningrad_2026-12-20.html),
[table](docs/source_kaliningrad_2026-12-20.csv).*

Each aircraft gives a clue every ten minutes. An aircraft with low NIC must be able to
"see" the jammer. One with normal NIC is probably below its horizon or far away.
`locate_source.py` tries every place on an 8 km grid and asks how well one jammer
there would explain all clues:

1. **Radio horizon.** The Earth is curved, so an aircraft at 10 km height can see a ground
   antenna up to about 410 km away, and a low aircraft much less.
2. **Power.** The signal gets weaker with distance. The true power is unknown, so many
   values are tried and averaged.
3. **Terrain.** `terrain.py` checks if a hill blocks the path (Copernicus DEM, 1 km cells).
4. **Least squares** then refines the best grid place to a point.
5. **Area.** The scores become probabilities. The 90% area is the smallest area that holds
   90% of the probability in this model. It is not a promise that the source is inside in 90%
   of real cases (see the test below).

Aircraft are not independent clues, because the model is wrong in the same way for all of
them. Counting them fully gave areas that were far too small, so their total weight is
limited. The limit was set on imaginary jammers of 20 December. It is a compromise: on that
day the 90% area held the true place in 100% of the Baltic cases, but only in 75% of the Alps
cases. A stricter limit fits the Alps better and makes the Baltic areas about four times larger.

### Test on imaginary jammers

`evaluate_source.py` takes the real routes of 22 and 23 December and gives them new NIC values
from a jammer at a random known place. The simulation includes things the estimator does
not know: receivers that differ, aircraft that vanish from ADS-B, slow recovery, faults,
unknown antenna height and jammers that are on for only part of the time.

| Case (62 to 64 jammers each) | Typical error | 90% of errors below | True place inside the 90% area | Typical 90% area |
|---|---|---|---|---|
| Baltic, one jammer: horizon only | 64 km | 280 km | 47% | 13,000 km² |
| Baltic, one jammer: horizon and power | **26 km** | 87 km | **100%** | 20,000 km² |
| Baltic with hills, terrain ignored | 31 km | 190 km | 90% | 27,000 km² |
| Baltic with hills, terrain used | 24 km | 190 km | 95% | 24,000 km² |
| Alps, terrain ignored | 74 km | 130 km | 72% | 22,000 km² |
| Alps, terrain used | 45 km | 138 km | **73%** | 13,000 km² |
| Baltic, **two** jammers | **118 km** | 312 km | **55%** | 30,000 km² |

- The horizon alone is not enough, because many jammers do not reach it.
- The "90%" area is not a true 90%. In the Baltic it is too careful (100% without hills). In
  the Alps it is too confident (73%), even with terrain.
- Terrain matters in the mountains and hardly matters in the flat Baltic.
- With two jammers the estimate breaks down, and nothing in the output warns about it. (The
  error is measured to one of the two, so finding the other one counts as a miss.)
- The usual error ellipse of least squares is not honest here. The formal 95% ellipse
  contained the true place in 52% of the Baltic cases without hills. With terrain it was 25%
  in the Baltic and 2% in the Alps. This is why the tool shows the grid area instead.

**The test is partly circular.** The simulation and the estimator both assume that power falls
as in free space, that the horizon works the same way, and that the jammer sends equally in all
directions. A side check changed one of these at a time (Baltic, no hills, 61 to 63 jammers
each, a coarser 16 km grid):

| Imaginary jammer | Typical error | True place inside the 90% area |
|---|---|---|
| Same as in the test | 26 km | 98% |
| Power falls faster with distance | 32 km | 98% |
| Weak effect on aircraft high above the jammer | 23 km | 98% |
| **Sends mainly into a 120° sector** | **161 km** | **39%** |

If the real jammer uses a directional antenna, the estimate can be far off, and nothing in the
output warns about it. This check is not part of the scripts.

All numbers are in [stage3_test.csv](docs/stage3_test.csv). The simulation and the weight limit
were improved twice after first results on 20 December and one early Alps run. The test
jammers in the table are new, but the Alps runs use the same traffic days as that early run.

### Result for the Kaliningrad region, 20 to 23 December 2026

- All 32 windows had enough affected aircraft. The areas overlap most around the northern
  coast of the Kaliningrad region, where one place is inside 31 of the 32 areas. This overlap
  alone proves **nothing**: with shuffled data it is just as high (97% to 100%), because
  very large areas always overlap.
- Better evidence is the size of the areas. In a side check on a 16 km grid the 90% area covers
  on average 15% of the searched area. When the affected label is shuffled among the
  aircraft, it covers about 75%. So the result comes from which aircraft were affected,
  not from the routes or the edge of the search.
- **Daytime estimates are weak.** They depend on the choice of the searched area. When the
  whole wider region is searched, 13 of the 16 windows between 06:00 and 18:00 UTC move by
  more than 190 km, most of them far to the north-east, where other sources are likely. The 12
  windows that start at 03:00, 18:00 and 21:00 stay within 40 km. Even inside the normal search
  area, the daytime points lie about 90 km east of the night ones. That is more likely a
  weakness of the method than a moving source.
- **The windows from 00:00 to 03:00 are weak too.** In a repeat of the wider search, three of the
  four moved by about 100 to 590 km. Only 53 to 89 aircraft fly in them, so there are few clues.
- The typical 90% area is 48,000 km² by day and night together, as large as a small country.
  From 21:00 to 24:00 UTC it is about 5,000 km².
- In the 12 evening and night windows, the typical point moves less than 15 km when NIC
  below 6 is used as the limit, or when the eastern, northern or southern edge of the data
  is cut off. A separate repeat on a coarser 16 km grid gave 8 to 32 km, with the largest
  shift when the southern edge was cut (at 53.5°N).
- The method does not always point there: imaginary jammers at six places in and around the
  region were found near their own place, with a typical shift of about 20 km or less.

The shuffling, the wider search and the last two points are side checks without terrain, and
they are not part of the scripts.

**What this does not show.** The agreement between windows is not independent proof, because
the same routes repeat every day and an error of the method would repeat with them. One jammer
is assumed, and there may be several or moving ones. A
[study by Gdynia Maritime University](https://www.defensenews.com/global/europe/2025/07/02/researchers-home-in-on-origins-of-russias-baltic-gps-jamming/)
traced events of spring 2025 to two sites on the coast of the same region. That fits
roughly, but it is about other events, and it was not used to check a distance.

The planned check with the Denver event of January 2022 is not done, because the data is not
available yet. It is the only one with a known source, so real accuracy is still **unknown**.

## Stage 4: 3D map with a time slider

The [map](https://ismailefeozcan.github.io/gps-jammer-hunter/) shows 32 windows of three hours. It
draws the aircraft at their height (12 times larger than real), or the share of affected
aircraft as columns, and the possible source area on the ground. The columns cover the whole
wider region (51 to 62°N, 10 to 34°E) and count aircraft as in stage 1. The estimate uses only
the aircraft from 51 to 57.5°N and 12 to 25.5°E.

- The source is always drawn as an area, never as a point.
- 20 of the 32 windows are grey and marked as weak: all that start at 00:00, 06:00, 09:00, 12:00
  and 15:00 UTC. The mark goes by the time of day, because at these hours the area often moves far
  when a wider region is searched. It was checked for these four days only (`STEADY_HOURS` in
  `build_viewer.py`), so check it again before using other days or regions.
- The other 12 windows stayed within 40 km in that check. This means steadier, not correct.
- The aircraft are ten-minute averages without aircraft addresses.

pydeck has no time slider outside a notebook. The page therefore uses
[deck.gl](https://deck.gl) directly, the library that pydeck is built on. A copy (MIT license) is in
`docs/lib/`, so the map needs no other server, no account and no key.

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
- The source estimate is an area under the assumption of one jammer, not an exact point.
- Simulated jammers are still cleaner than real ones: a simulated event has about 12 low
  readings, a real one near Kaliningrad about 4.
- Aircraft that lose GPS completely are not used as clues, although they may be the closest.
- The method is not new. It builds on published research, including "Jammer on
  the Horizon" (Schäfer et al.), work by the Stanford GPS Lab (Liu et al., 2022) and
  [Locating GNSS Interference Sources using ADS-B with Non-linear Least Squares](https://navi.ion.org/content/72/3/navi.716)
  (NAVIGATION, 2025).

**AI-assisted project.** I defined the problem, the scope and the limits, and made
adjustments along the way.

## Data and license

Aircraft data comes from [adsb.lol](https://adsb.lol) and is available under the
[Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
The raw data files are not stored in this repository.
The tables, the maps and the data of the 3D map in `docs/` are derived from it and are shared under the same license.
Borders are from [Natural Earth](https://www.naturalearthdata.com/) (public domain).
Terrain: produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and
Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights
reserved.
