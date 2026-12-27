"""Stage 2 test: how good is the simple rule, and is a trained model better?

Nobody publishes labels for real events, so we build a test with known answers:
  - Background: real traffic over Germany, where shared low NIC is rare. Its real
    low-NIC events belong to single aircraft, so the right answer is "not shared".
  - We keep a random part of the aircraft, to match the thin Baltic traffic.
  - We switch on imaginary jammers and lower the NIC of real aircraft in range.
    For these events the right answer is "shared".

The model is trained on one day and scored on other days. A good score here shows
that the method works on OUR imaginary jammers. It is not proof for real ones.

Usage (needs data/germany_<date>.parquet for each day):
    python scripts/evaluate_events.py
"""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_map import prepare_points
from check_nic_nacp import REGIONS
from classify_events import (MIN_AFFECTED_OTHERS, RING, add_slots, apply_rule,
                             count_others, find_events)

TRAIN_DAY = "2026-12-20"
TEST_DAYS = ["2026-12-22", "2026-12-23"]
KEEP_AIRCRAFT = 0.1   # gives about 5 other aircraft per event, as in the Baltic data
RUNS_PER_DAY = 60
JAMMERS_PER_RUN = 2
EARTH_KM = 6371.0
# Own duration or NIC values are left out on purpose: they would let the model
# recognise our simulation instead of learning what the surroundings look like.
NAMES = ("others", "affected_others", "share")
SAME_AS_RULE = [f"{name}_{RING}" for name in NAMES]
ALL_FEATURES = [f"{name}_{ring}" for ring in (0, 1, 2) for name in NAMES] + ["altitude_ft"]


def distance_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def radio_horizon_km(altitude_ft, antenna_m):
    """Usual 4/3 Earth formula: 4.12 * (sqrt(h1) + sqrt(h2)), heights in metres."""
    altitude_m = np.maximum(np.nan_to_num(altitude_ft), 0) * 0.3048
    return 4.12 * (np.sqrt(altitude_m) + math.sqrt(antenna_m))


def add_jammer(adsb, box, rng, reach_km=(40, 250)):
    """Lower the NIC of aircraft in range of one random jammer. Changes adsb."""
    south, north, west, east = box
    lat, lon = rng.uniform(south, north), rng.uniform(west, east)
    reach = rng.uniform(*reach_km)
    start = adsb["time"].min() + pd.Timedelta(hours=rng.uniform(3, 20))
    end = start + pd.Timedelta(hours=rng.uniform(0.5, 6))
    distance = distance_km(adsb["lat"].to_numpy(), adsb["lon"].to_numpy(), lat, lon)
    visible = distance < radio_horizon_km(adsb["altitude_ft"].to_numpy(),
                                          rng.uniform(5, 50))
    # No sharp edge: the chance of a low reading falls slowly around the reach.
    chance = 1 / (1 + np.exp((distance - reach) / (0.15 * reach)))
    # Receivers differ: some aircraft hardly notice the jammer.
    codes, names = pd.factorize(adsb["icao"])
    chance = chance * rng.uniform(0.1, 1, len(names))[codes]
    hit = (visible & adsb["time"].between(start, end).to_numpy()
           & (rng.random(len(adsb)) < chance))
    adsb["injected"] |= hit
    adsb["is_low"] |= hit


def describe(adsb):
    """Find the events and compute the numbers that the rule and model use."""
    low, events = find_events(adsb)
    for ring in (0, 1, 2):
        counts = count_others(adsb, low, events, ring)
        events[f"others_{ring}"] = counts["others"]
        events[f"affected_others_{ring}"] = counts["affected_others"]
        events[f"share_{ring}"] = counts["affected_others"] / counts["others"].clip(lower=1)
    events["altitude_ft"] = events["altitude_ft"].fillna(0)
    events["truth"] = low.groupby("event")["injected"].mean() > 0.5
    for ring in (1, 2):
        events[f"label_{ring}"] = apply_rule(events.assign(
            others=events[f"others_{ring}"],
            affected_others=events[f"affected_others_{ring}"]))
    return events


def simulate_day(path, box, seed, reach_km, runs=RUNS_PER_DAY):
    """Many runs over the same day, each with other aircraft and other jammers."""
    points = pd.read_parquet(path)
    rng = np.random.default_rng(seed)
    everything = add_slots(prepare_points(points))
    names = everything["icao"].unique()
    results = []
    for run in range(runs):
        kept = names[rng.random(len(names)) < KEEP_AIRCRAFT]
        adsb = everything[everything["icao"].isin(kept)].reset_index(drop=True)
        adsb["injected"] = False
        for _ in range(JAMMERS_PER_RUN):
            add_jammer(adsb, box, rng, reach_km)
        results.append(describe(adsb).assign(run=run))
    return pd.concat(results, ignore_index=True)


def rates(flagged, truth):
    """Detection rate and false alarm rate."""
    return flagged[truth].mean(), flagged[~truth].mean()


def flag_like_rule(scores, usable, truth, false_alarm_rate):
    """Flag the highest scores, with the same false alarm rate as the rule.

    Without this, a method could look better only because it says "shared" more
    often. Events with too few neighbours are never flagged, as in the rule.
    """
    scores = np.where(usable, scores, -np.inf)
    limit = np.quantile(scores[~truth], 1 - false_alarm_rate, method="higher")
    return scores > limit


def bootstrap_difference(icao, first, second, seed=0, rounds=1000):
    """95% range of the gain in detection rate, resampling whole aircraft."""
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({"icao": icao, "gain": first.astype(int) - second.astype(int)})
    per_aircraft = table.groupby("icao")["gain"].agg(["sum", "size"]).to_numpy()
    picks = rng.integers(0, len(per_aircraft), (rounds, len(per_aircraft)))
    totals = per_aircraft[picks].sum(axis=1)
    return np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])


def compare(train, test):
    """Score every method on the test events. One row per method."""
    truth = test["truth"].to_numpy()
    rule = (test[f"label_{RING}"] == "shared").to_numpy()
    allowed = rates(rule, truth)[1]
    usable = (test[f"others_{RING}"] >= MIN_AFFECTED_OTHERS).to_numpy()
    rows = [("rule", *rates(rule, truth), np.nan, np.nan)]
    narrow = (test["label_1"] == "shared").to_numpy()
    rows.append(("rule, neighbours only (ring 1)", *rates(narrow, truth), np.nan, np.nan))
    fit = train[train[f"others_{RING}"] >= MIN_AFFECTED_OTHERS]
    for kind, columns in (("same numbers as rule", SAME_AS_RULE),
                          ("all numbers", ALL_FEATURES)):
        models = {
            "logistic regression": make_pipeline(
                StandardScaler(), LogisticRegression(class_weight="balanced")),
            "random forest": RandomForestClassifier(
                n_estimators=300, min_samples_leaf=10, class_weight="balanced",
                random_state=0, n_jobs=-1),
        }
        for name, model in models.items():
            model.fit(fit[columns], fit["truth"])
            scores = model.predict_proba(test[columns])[:, 1]
            flagged = flag_like_rule(scores, usable, truth, allowed)
            low, high = bootstrap_difference(test["icao"].to_numpy()[truth],
                                             flagged[truth], rule[truth])
            rows.append((f"{name}, {kind}", *rates(flagged, truth), low, high))
    return pd.DataFrame(rows, columns=["method", "detection_rate", "false_alarm_rate",
                                       "gain_low", "gain_high"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--region", default="germany", choices=REGIONS)
    parser.add_argument("--out", type=Path, default=Path("docs/stage2_test.csv"))
    args = parser.parse_args()

    box = REGIONS[args.region]
    jobs = [("train", TRAIN_DAY, (40, 250))]
    jobs += [("normal", day, (40, 250)) for day in TEST_DAYS]
    jobs += [("short reach", day, (20, 80)) for day in TEST_DAYS]
    with ProcessPoolExecutor() as pool:
        futures = [pool.submit(simulate_day, Path("data") / f"{args.region}_{day}.parquet",
                               box, seed, reach)
                   for seed, (_, day, reach) in enumerate(jobs)]
        tables = [future.result().assign(set=name)
                  for (name, _, _), future in zip(jobs, futures)]
    events = pd.concat(tables, ignore_index=True)

    train, results = events[events["set"] == "train"], []
    for name in ("train", "normal", "short reach"):
        part = events[events["set"] == name]
        single = part[~part["truth"]]
        print(f"{name}: {part['truth'].sum()} shared events (simulated), {len(single)} "
              f"single events (real, {single['icao'].nunique()} different aircraft), "
              f"median others {part[f'others_{RING}'].median():.0f}")
        if name == "train":
            continue
        results.append(compare(train, part).assign(jammers=name))
        print(results[-1].round(3).to_string(index=False))
        print(pd.crosstab(part["truth"].map({True: "truly shared", False: "truly single"}),
                          part[f"label_{RING}"]).to_string(), "\n")
    pd.concat(results).round(4).to_csv(args.out, index=False)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
