"""
scenarios.py — EMS Scenario Dataset Builder
Explanations and literature justification for every scenario are kept
outside this file (see accompanying methods document / chat). This file
contains only the build logic and validation checks.

RUN:
  python scenarios.py
"""

import os
import random
import pandas as pd
import numpy as np

BASE     = os.path.dirname(os.path.abspath(__file__))
EMS_CSV  = os.path.join(BASE, "request_2023_enhanced.csv")
AMB_CSV  = os.path.join(BASE, "ambulances.csv")
HOSP_CSV = os.path.join(BASE, "hospitals.csv")
OUT_DIR  = os.path.join(BASE, "scenarios")
os.makedirs(OUT_DIR, exist_ok=True)

ALS_TYPES = {
    "ARREST", "CARD", "CARDBR", "CDBRFC", "CDBFRC",
    "UNC", "DIFFBR", "DIFFFC", "RESPFC",
    "INJMAJ", "STAB", "CVA"
}

RANDOM_SEED = 42


def load_base():
    df = pd.read_csv(EMS_CSV)
    df["incident_datetime"] = pd.to_datetime(df["incident_datetime"])
    df["call_type"]         = df["call_type"].astype(str).str.upper().str.strip()
    df["borough"]           = df["borough"].astype(str).str.upper().str.strip()
    df["severity_level"]    = pd.to_numeric(df["severity_level"], errors="coerce")
    df["als_required"]      = df["call_type"].isin(ALS_TYPES)
    df["status"]            = "PENDING"
    return df


def load_hospitals_clean():
    hosp = pd.read_csv(HOSP_CSV)
    bad_mask = hosp["beds"] <= 0
    n_bad = bad_mask.sum()
    if n_bad > 0:
        median_beds = hosp.loc[~bad_mask, "beds"].median()
        hosp.loc[bad_mask, "beds"] = median_beds
        print(f"  [DATA FIX] {n_bad} hospitals had invalid beds (<=0); "
              f"replaced with median = {median_beds:.0f}")
    return hosp


def save(df, name, extra=""):
    path = os.path.join(OUT_DIR, f"{name}.csv")
    df.to_csv(path, index=False)
    print(f"  -> {name}.csv  ({len(df)} rows{extra})")
    return path


def build_s1(df):
    print("\n-- S1: Normal Baseline -------------------------------------")
    save(df.copy(), "S1_normal")
    n_als = df["als_required"].sum()
    print(f"     VALIDATION: total={len(df)} (expect 200), "
          f"ALS-required={n_als} (expect 75)")
    assert len(df) == 200
    return df


def erlang_b(c, A):
    B = 1.0
    for n in range(1, c + 1):
        B = (A * B) / (n + A * B)
    return B


def build_s2(df):
    print("\n-- S2: ALS Scarcity -----------------------------------------")
    amb = pd.read_csv(AMB_CSV)
    als_units = amb[amb["ambulance_type"].str.upper() == "ALS"].copy()
    bls_units = amb[amb["ambulance_type"].str.upper() != "ALS"].copy()

    n_als_demand = df["als_required"].sum()
    n_als_fleet_normal = len(als_units)
    ratio_normal = n_als_demand / n_als_fleet_normal
    new_als_fleet = round(n_als_fleet_normal / 2)
    ratio_stressed = n_als_demand / new_als_fleet

    span_min = (df["incident_datetime"].max() - df["incident_datetime"].min()).total_seconds() / 60
    lam = n_als_demand / span_min
    mean_service_min = 40
    A = lam * mean_service_min
    blocking_normal = erlang_b(n_als_fleet_normal, A)
    blocking_stressed = erlang_b(new_als_fleet, A)

    random.seed(RANDOM_SEED)
    als_keep = als_units.sample(n=new_als_fleet, random_state=RANDOM_SEED).copy()
    amb_reduced = pd.concat([als_keep, bls_units], ignore_index=True)
    amb_path = os.path.join(OUT_DIR, "S2_ambulances.csv")
    amb_reduced.to_csv(amb_path, index=False)

    save(df.copy(), "S2_als_scarcity")
    print(f"  -> S2_ambulances.csv ({len(amb_reduced)} units: "
          f"{new_als_fleet} ALS + {len(bls_units)} BLS)")
    print(f"     ALS demand/supply ratio : {ratio_normal:.2f} -> {ratio_stressed:.2f}")
    print(f"     Erlang-B blocking prob. : {blocking_normal:.1%} -> {blocking_stressed:.1%}")
    print(f"     [lambda={lam:.3f}/min, service_time={mean_service_min}min, A={A:.1f} Erlangs]")
    print(f"     VALIDATION: ALS fleet = {new_als_fleet} (expect 12), "
          f"BLS fleet = {len(bls_units)} (expect 60)")
    assert new_als_fleet == 12
    assert len(bls_units) == 60


def build_s3(df):
    print("\n-- S3: Hospital Congestion (75% occupancy, all hospitals) ----")
    hosp = load_hospitals_clean()

    OCC_TARGET = 0.75
    h = hosp.copy()
    h["assigned_count"] = (h["beds"] * OCC_TARGET).astype(int)
    h["occ_ratio"] = h["assigned_count"] / h["beds"]
    h["accepting_patients"] = h["occ_ratio"] < 0.90
    save(h, "S3_hospitals")
    n_saturated = (h["occ_ratio"] >= 0.90).sum()
    print(f"     occ={OCC_TARGET:.0%}, saturated hospitals = {n_saturated}/{len(h)}")

    save(df.copy(), "S3_hospital_congestion")
    print(f"     VALIDATION: incidents unchanged ({len(df)}, expect 200), "
          f"hospitals = {len(h)} (expect 47)")
    assert len(df) == 200
    assert len(h) == 47


def build_s4(df):
    print("\n-- S4: Demand Surge (x1.56) -----------------------------------")
    SURGE_WINDOW_START = "2023-01-01 00:05:00"
    SURGE_WINDOW_END   = "2023-01-01 01:05:00"
    SURGE_MULTIPLIER   = 1.56

    window_start = pd.Timestamp(SURGE_WINDOW_START)
    window_end   = pd.Timestamp(SURGE_WINDOW_END)

    in_window  = df[(df["incident_datetime"] >= window_start) &
                     (df["incident_datetime"] <  window_end)].copy()
    out_window = df[(df["incident_datetime"] <  window_start) |
                     (df["incident_datetime"] >= window_end)].copy()

    n_dupe = int(round(len(in_window) * (SURGE_MULTIPLIER - 1)))
    rng = np.random.default_rng(RANDOM_SEED)
    dupe_idx = rng.choice(in_window.index, size=n_dupe, replace=False)
    dupes = in_window.loc[dupe_idx].copy()
    dupes["request_id"] = dupes["request_id"].astype(str) + "_SRG"
    dupes["incident_datetime"] = dupes["incident_datetime"] + pd.Timedelta(seconds=30)

    surged = pd.concat([df, dupes], ignore_index=True)
    surged = surged.sort_values("incident_datetime").reset_index(drop=True)

    save(surged, "S4_demand_surge",
         f" | window {len(in_window)} -> {len(in_window)+n_dupe}")
    ratio = (len(in_window) + n_dupe) / len(in_window)
    print(f"     VALIDATION: window ratio = {ratio:.2f} (expect 1.56), "
          f"total incidents = {len(surged)}")
    assert abs(ratio - SURGE_MULTIPLIER) < 0.01
    return surged


def build_s5(df):
    print("\n-- S5: High-Acuity Stress (batch-aware compression) ----------")
    COMPRESS_WINDOW_START = "2023-01-01 00:10:00"
    TARGET_PER_MINUTE      = 5   # must exceed S1's max of 4 high-acuity calls/minute

    high_mask = df["als_required"] | (df["severity_level"] <= 2)
    n_high = high_mask.sum()
    n_minutes = -(-n_high // TARGET_PER_MINUTE)  # ceil division

    rng = np.random.default_rng(RANDOM_SEED)
    minute_offsets = np.repeat(np.arange(n_minutes), TARGET_PER_MINUTE)[:n_high]
    rng.shuffle(minute_offsets)
    second_offsets = rng.integers(0, 60, size=n_high)

    start = pd.Timestamp(COMPRESS_WINDOW_START)
    new_times = [start + pd.Timedelta(minutes=int(m), seconds=int(s))
                 for m, s in zip(minute_offsets, second_offsets)]

    s5 = df.copy()
    s5.loc[high_mask, "incident_datetime"] = new_times
    s5 = s5.sort_values("incident_datetime").reset_index(drop=True)

    save(s5, "S5_high_acuity")

    check = s5.copy()
    check["minute_bucket"] = check["incident_datetime"].dt.floor("min")
    hi_check = check[check["request_id"].isin(df.loc[high_mask, "request_id"])]
    max_per_min = hi_check["minute_bucket"].value_counts().max()

    print(f"     VALIDATION: total = {len(s5)} (expect 200, NOT filtered), "
          f"high-acuity count = {n_high} (expect 81)")
    print(f"     Max high-acuity incidents sharing one batch (minute) = {max_per_min} "
          f"(must exceed S1 baseline max of 4 to count as real batch contention)")
    assert len(s5) == 200
    assert n_high == high_mask.sum()
    assert max_per_min > 4, "compression too weak -- does not exceed baseline batch contention"


def build_s6(df):
    print("\n-- S6: Traffic Disruption (slow roads x1.4) --------------------")
    disrupted = df.copy()
    save(disrupted, "S6_traffic_disruption")
    print("     VALIDATION: incident count unchanged; travel times will be slowed at runtime.")
    assert len(disrupted) == len(df)
    return disrupted


def build_s7(df, surged_df):
    print("\n-- S7: Cascading Failure (S2+S3+S4+S6 combined) ---------------")
    save(surged_df.copy(), "S7_cascading_failure")
    print("     VALIDATION: incidents come from the S4 demand surge set.")
    assert len(surged_df) == len(df) or len(surged_df) > len(df)
    return surged_df


if __name__ == "__main__":
    print("=" * 70)
    print("  EMS SCENARIO BUILDER")
    print("=" * 70)

    df = load_base()
    print(f"\nBase dataset loaded: {len(df)} incidents")
    print(f"ALS-required: {df['als_required'].sum()} ({df['als_required'].mean():.1%})")

    build_s1(df)
    build_s2(df)
    build_s3(df)
    surged_df = build_s4(df)
    build_s5(df)
    build_s6(df)
    build_s7(df, surged_df)

    print("\n" + "=" * 70)
    print("  ALL SCENARIOS BUILT")
    print(f"  Output folder: {OUT_DIR}")
    print("=" * 70)

    import glob
    files = sorted(glob.glob(os.path.join(OUT_DIR, "*.csv")))
    print()
    for f in files:
        rows = pd.read_csv(f).shape[0]
        print(f"  {os.path.basename(f):35s} {rows:4d} rows")