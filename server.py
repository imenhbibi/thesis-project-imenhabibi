"""
server.py — EMS Simulation Server (traceable + queueing edition)
================================================================
Manages all shared state: incident queue, ambulance fleet, hospital registry.
All other files (baselines.py, llm_agent.py) import this module.

What changed vs the previous version (all additive / backward compatible)
-------------------------------------------------------------------------
1. SCENARIO-AWARE SEEDED HOSPITAL OCCUPANCY
   init() now seeds realistic starting occupancy instead of leaving every
   hospital at 0. The distribution is chosen from SCENARIO_NAME:
     - S3 / S7  -> Normal(0.80, 0.10) clipped [0.55, 0.98]  (congested)
     - everything else (incl. S1) -> Normal(0.35, 0.12) clipped [0.05, 0.85]
   A fixed OCCUPANCY_SEED makes this reproducible. If a hospitals CSV already
   ships a non-zero assigned_count (e.g. S3_hospitals.csv from scenarios.py),
   that file's occupancy is RESPECTED and not overwritten, unless
   FORCE_OCCUPANCY_INIT is set True.

2. WAITING-QUEUE / REQUEUEING (point #7 of the spec)
   An incident is no longer failed just because no unit was free in the
   minute it arrived. get_next_batch() now drains a separate waiting queue
   FIRST (waiters get priority), then adds the fresh time-bucket arrivals.
   Callers mark an unserved-but-retryable incident with requeue_incident();
   it stays PENDING, gets a REQUEUED trace row, and is retried next batch.
   fail_request() is now reserved for TERMINAL failure only — the runners
   call it just once, at the end, for incidents that could never be served
   (no ambulance is BUSY, so nothing will ever free up).

3. THREE TRACE FILES  (written by this module so every runner shares them)
     ambulance_timeline_<scenario>_<strategy>.csv
     hospital_timeline_<scenario>_<strategy>.csv
     incident_debug_<scenario>_<strategy>.csv
   Runners call the log_* helpers below; paths are set in init() from
   SCENARIO_NAME + STRATEGY_NAME (set by the caller before init()).

4. NEW PER-INCIDENT FIELDS: times_requeued, wait_minutes
   Tracked in _requests_df and surfaced by incident debug rows.

Nothing was removed. RESULTS_CSV / DECISIONS_CSV and every existing function
signature are unchanged, so the old metrics keep working.
"""

import os
import csv
import math
import random
from datetime import datetime, timedelta
import pandas as pd
import routing

BASE = os.path.dirname(os.path.abspath(__file__))

# ── File paths — callers (baselines.py, llm_agent.py) override these ──────────
REQUESTS_CSV   = os.path.join(BASE, "request_2023_enhanced.csv")
AMBULANCES_CSV = os.path.join(BASE, "ambulances.csv")
HOSPITALS_CSV  = os.path.join(BASE, "hospitals.csv")
RESULTS_CSV    = os.path.join(BASE, "simulation_results.csv")
DECISIONS_CSV  = os.path.join(BASE, "simulation_decisions.csv")
TRAFFIC_MULTIPLIER = 1.0

# ── Trace-file identity (callers set these BEFORE init) ───────────────────────
# e.g. SCENARIO_NAME = "S1_normal", STRATEGY_NAME = "greedy"
SCENARIO_NAME = "unknown_scenario"
STRATEGY_NAME = "unknown_strategy"

# Trace-file paths — filled in by init() from SCENARIO_NAME / STRATEGY_NAME.
AMB_TIMELINE_CSV  = None
HOSP_TIMELINE_CSV = None
INCIDENT_DEBUG_CSV = None

# ── Occupancy-init controls ───────────────────────────────────────────────────
OCCUPANCY_SEED = 42
# If a hospitals CSV already provides non-zero occupancy (like S3_hospitals.csv),
# we normally keep it. Set True to ALWAYS re-seed from the Normal distributions
# instead. Default True so S3/S7 use the prompt-specified N(0.80, 0.10) spread
# rather than scenarios.py's flat 75%.
FORCE_OCCUPANCY_INIT = True

# Scenario names that should start congested.
CONGESTED_SCENARIOS = {"S3_hospital_congestion", "S7_cascading_failure"}

# ── Clinical constants ─────────────────────────────────────────────────────────
ALS_REQUIRED_TYPES = {
    "ARREST", "CARD", "CARDBR", "CDBRFC", "CDBFRC",
    "UNC", "DIFFBR", "DIFFFC", "RESPFC",
    "INJMAJ", "STAB", "CVA"
}
HOSP_SATURATION_THRESHOLD = 0.90

# When a hospital receives a patient we bump occupancy; after an assumed
# service time the bed frees again. This is the offload/turnaround assumption
# used to emit HOSPITAL_RELEASE trace rows.
HOSPITAL_SERVICE_MIN = 60.0

# ── In-memory state ────────────────────────────────────────────────────────────
_requests_df   = None
_ambulances_df = None
_hospitals_df  = None
# pending hospital bed-releases: list of (release_time, hospital_id, request_id)
_hospital_release_queue = []

# ── Output schema (results CSV — unchanged) ────────────────────────────────────
RESULT_FIELDS = [
    "request_id", "batch_number", "mode", "status",
    "incident_datetime", "minute_bucket",
    "call_type", "severity_level", "borough", "als_required",
    "ambulance_id", "ambulance_type", "ambulance_borough",
    "eta_minutes", "distance_to_scene_km", "als_bls_match",
    "hospital_id", "hospital_name", "hospital_borough",
    "hospital_occ_ratio", "t_transport_min", "hospital_distance_km",
    "t_scene_min", "t_offload_min", "t_mission_min", "busy_until",
    "fallback_used", "llm_invalid_json",
    "candidate_als_available", "candidate_bls_available",
    "num_available_ambulances", "num_available_als",
    "num_available_bls", "num_available_hospitals",
    "triage_reasoning", "logistics_reasoning", "hospital_reasoning",
    "failure_reason",
    # new (appended at the end so old readers still line up on the earlier cols)
    "times_requeued", "wait_minutes",
    "saved_at",
]

# ── Trace-file schemas ─────────────────────────────────────────────────────────
AMB_TIMELINE_FIELDS = [
    "event_time", "event_type", "request_id", "ambulance_id", "ambulance_type",
    "previous_status", "new_status", "dispatch_time", "eta_minutes",
    "scene_time_min", "transport_time_min", "offload_time_min",
    "mission_time_min", "busy_until",
    "available_als_count", "available_bls_count", "available_total_count",
    "chosen_rank", "reason",
]

HOSP_TIMELINE_FIELDS = [
    "event_time", "event_type", "request_id", "hospital_id", "hospital_name",
    "previous_occupancy_ratio", "new_occupancy_ratio", "capacity",
    "current_load", "transport_time_min", "distance_km", "is_saturated",
    "reason",
]

INCIDENT_DEBUG_FIELDS = [
    "request_id", "incident_datetime", "minute_bucket", "processed_time",
    "batch_number", "call_type", "severity_level", "borough", "als_required",
    "status", "chosen_ambulance_id", "chosen_ambulance_type",
    "ambulance_eta_min", "ambulance_busy_until", "als_bls_match",
    "fallback_used", "fallback_reason", "chosen_hospital_id",
    "chosen_hospital_name", "hospital_occupancy_before",
    "hospital_occupancy_after", "transport_time_min", "mission_time_min",
    "failure_reason", "available_als_count", "available_bls_count",
    "available_total_count", "available_hospital_count",
    "times_requeued", "wait_minutes", "decision_summary",
]


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _as_bool(x, default=True):
    if pd.isna(x):
        return default
    return str(x).strip().lower() in ["true", "1", "yes", "y", "available"]


def _safe_float(x, default=0.0):
    try:
        return default if pd.isna(x) else float(x)
    except Exception:
        return default


def _safe_int(x, default=0):
    try:
        return default if pd.isna(x) else int(float(x))
    except Exception:
        return default


def _normalize_time(x):
    try:
        return pd.to_datetime(x)
    except Exception:
        return pd.NaT


def _minute_bucket(dt):
    return pd.NaT if pd.isna(dt) else dt.floor("min")


def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(float, [lat1, lon1, lat2, lon2])
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1))
         * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def eta_minutes(lat1, lon1, lat2, lon2, borough=""):
    """Return (eta_min, dist_km) using Haversine + borough speed."""
    speed_map = {
        "MANHATTAN": 20.0, "BROOKLYN": 28.0, "BRONX": 30.0,
        "QUEENS": 32.0, "STATEN ISLAND": 38.0,
        "RICHMOND / STATEN ISLAND": 38.0,
    }
    speed = speed_map.get(str(borough).upper().strip(), 28.0)
    d_km  = haversine(lat1, lon1, lat2, lon2)
    eta   = (d_km / max(speed, 1.0)) * 60.0 + 1.5
    eta   = eta * TRAFFIC_MULTIPLIER
    return round(eta, 2), round(d_km, 3)


def _append_csv(path, row, fieldnames=None):
    exists = os.path.exists(path)
    fieldnames = fieldnames or list(row.keys())
    clean_row  = {k: row.get(k, "") for k in fieldnames}
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(clean_row)


# ══════════════════════════════════════════════════════════════════════════════
# INIT
# ══════════════════════════════════════════════════════════════════════════════

def _seed_hospital_occupancy():
    """
    Give every hospital a realistic non-zero starting occupancy.

    - Congested scenarios (S3, S7): Normal(0.80, 0.10) clipped [0.55, 0.98]
    - Everything else (incl. S1):   Normal(0.35, 0.12) clipped [0.05, 0.85]

    If the loaded hospitals CSV already carries occupancy (any assigned_count
    > 0) we respect it, because scenarios.py' S3_hospitals.csv preloads its
    own 75% occupancy. Set FORCE_OCCUPANCY_INIT=True to override that.
    """
    global _hospitals_df

    already_has_occupancy = (_hospitals_df["assigned_count"] > 0).any()
    if already_has_occupancy and not FORCE_OCCUPANCY_INIT:
        print(f"[SERVER] Hospital occupancy taken from CSV "
              f"(assigned_count already set for "
              f"{int((_hospitals_df['assigned_count'] > 0).sum())} hospitals).")
        return "from_csv"

    congested = SCENARIO_NAME in CONGESTED_SCENARIOS
    mean, std, lo, hi = (0.80, 0.10, 0.55, 0.98) if congested else (0.35, 0.12, 0.05, 0.85)

    rng = random.Random(OCCUPANCY_SEED)
    for idx, row in _hospitals_df.iterrows():
        beds  = max(_safe_int(row.get("beds", 100), 100), 1)
        ratio = rng.gauss(mean, std)
        ratio = max(lo, min(hi, ratio))
        # Floor at 1 patient so no hospital ever starts at exactly 0 occupancy
        # (a tiny hospital can otherwise round 0.05*beds down to 0).
        _hospitals_df.at[idx, "assigned_count"] = max(int(round(ratio * beds)), 1)
        # re-derive the accepting flag from the seeded occupancy
        occ = min(_hospitals_df.at[idx, "assigned_count"] / beds, 1.0)
        _hospitals_df.at[idx, "accepting_patients"] = occ < HOSP_SATURATION_THRESHOLD

    label = "congested(0.80)" if congested else "normal(0.35)"
    print(f"[SERVER] Seeded hospital occupancy [{label}] "
          f"seed={OCCUPANCY_SEED} scenario={SCENARIO_NAME}")
    return "seeded"


def _set_trace_paths():
    """Derive trace-file paths from SCENARIO_NAME + STRATEGY_NAME, next to RESULTS_CSV."""
    global AMB_TIMELINE_CSV, HOSP_TIMELINE_CSV, INCIDENT_DEBUG_CSV
    out_dir = os.path.dirname(os.path.abspath(RESULTS_CSV)) or BASE
    tag = f"{SCENARIO_NAME}_{STRATEGY_NAME}"
    AMB_TIMELINE_CSV   = os.path.join(out_dir, f"ambulance_timeline_{tag}.csv")
    HOSP_TIMELINE_CSV  = os.path.join(out_dir, f"hospital_timeline_{tag}.csv")
    INCIDENT_DEBUG_CSV = os.path.join(out_dir, f"incident_debug_{tag}.csv")


def init(clear_outputs=True, max_requests=None):
    """Load all datasets into memory and reset simulation state."""
    global _requests_df, _ambulances_df, _hospitals_df, _hospital_release_queue

    _set_trace_paths()
    _hospital_release_queue = []

    # ── Incidents ──────────────────────────────────────────────────────────────
    _requests_df = pd.read_csv(REQUESTS_CSV)

    if "request_id" not in _requests_df.columns:
        col = "cad_incident_id" if "cad_incident_id" in _requests_df.columns else None
        _requests_df["request_id"] = (
            _requests_df[col].astype(str) if col else _requests_df.index.astype(str)
        )

    _requests_df["request_id"]        = _requests_df["request_id"].astype(str)
    _requests_df["call_type"]         = _requests_df.get("call_type", pd.Series("UNKNOW", index=_requests_df.index)).astype(str).str.upper().str.strip()
    _requests_df["borough"]           = _requests_df["borough"].astype(str).str.upper().str.strip()
    _requests_df["incident_datetime"] = _requests_df["incident_datetime"].apply(_normalize_time)
    _requests_df["minute_bucket"]     = _requests_df["incident_datetime"].apply(_minute_bucket)
    _requests_df["status"]            = "PENDING"
    _requests_df["als_required"]      = _requests_df["call_type"].isin(ALS_REQUIRED_TYPES)
    # NEW queueing bookkeeping
    _requests_df["times_requeued"]    = 0
    _requests_df["wait_minutes"]      = 0.0
    _requests_df["in_waiting_queue"]  = False
    _requests_df = _requests_df.sort_values("incident_datetime").reset_index(drop=True)

    if max_requests is not None:
        _requests_df = _requests_df.head(int(max_requests)).copy()

    # ── Ambulances ─────────────────────────────────────────────────────────────
    _ambulances_df = pd.read_csv(AMBULANCES_CSV)
    _ambulances_df["ambulance_id"]       = _ambulances_df["ambulance_id"].astype(str)
    _ambulances_df["ambulance_type"]     = _ambulances_df["ambulance_type"].astype(str).str.upper().str.strip()
    _ambulances_df["borough"]            = _ambulances_df["borough"].astype(str).str.upper().str.strip()
    _ambulances_df["available"]          = _ambulances_df.get("available", pd.Series(True, index=_ambulances_df.index)).apply(_as_bool)
    _ambulances_df["dispatch_count"]     = _ambulances_df.get("dispatch_count", pd.Series(0, index=_ambulances_df.index)).apply(_safe_int)
    _ambulances_df["current_request_id"] = ""
    _ambulances_df["busy_until"]         = pd.NaT
    _ambulances_df["total_busy_minutes"] = 0.0
    _ambulances_df["total_distance_km"]  = 0.0

    # ── Hospitals ──────────────────────────────────────────────────────────────
    _hospitals_df = pd.read_csv(HOSPITALS_CSV)
    _hospitals_df["hospital_id"] = _hospitals_df["hospital_id"].astype(str)

    if "facility_name" not in _hospitals_df.columns and "name" in _hospitals_df.columns:
        _hospitals_df["facility_name"] = _hospitals_df["name"]

    _hospitals_df["borough"]            = _hospitals_df["borough"].astype(str).str.upper().str.strip()
    _hospitals_df["accepting_patients"] = _hospitals_df.get("accepting_patients", pd.Series(True, index=_hospitals_df.index)).apply(_as_bool)
    _hospitals_df["assigned_count"]     = _hospitals_df.get("assigned_count", pd.Series(0, index=_hospitals_df.index)).apply(_safe_int)
    _hospitals_df["beds"]               = _hospitals_df.get("beds", pd.Series(100, index=_hospitals_df.index)).apply(lambda x: max(_safe_int(x, 100), 1))

    # NEW: realistic seeded occupancy
    _seed_hospital_occupancy()

    # ── Clear output files ─────────────────────────────────────────────────────
    if clear_outputs:
        for p in [RESULTS_CSV, DECISIONS_CSV,
                  AMB_TIMELINE_CSV, HOSP_TIMELINE_CSV, INCIDENT_DEBUG_CSV]:
            if p and os.path.exists(p):
                os.remove(p)

    # ── INITIAL_OCCUPANCY trace rows for every hospital ────────────────────────
    for _, h in _hospitals_df.iterrows():
        beds = max(_safe_int(h["beds"], 100), 1)
        load = _safe_int(h["assigned_count"])
        occ  = min(load / beds, 1.0)
        log_hospital_event(
            event_time=str(_requests_df["incident_datetime"].min()),
            event_type="INITIAL_OCCUPANCY",
            request_id="", hospital_id=str(h["hospital_id"]),
            hospital_name=str(h.get("facility_name", "")),
            prev_occ="", new_occ=round(occ, 3), capacity=beds, load=load,
            transport_min="", distance_km="",
            is_saturated=occ >= HOSP_SATURATION_THRESHOLD,
            reason=f"seed={OCCUPANCY_SEED} scenario={SCENARIO_NAME}",
        )

    print(
        f"[SERVER] {len(_requests_df)} requests "
        f"({int(_requests_df['als_required'].sum())} ALS-required) | "
        f"{len(_ambulances_df)} ambulances "
        f"({int((_ambulances_df['ambulance_type'] == 'ALS').sum())} ALS) | "
        f"{len(_hospitals_df)} hospitals"
    )
    print(f"[SERVER] Trace files -> {os.path.basename(AMB_TIMELINE_CSV)}, "
          f"{os.path.basename(HOSP_TIMELINE_CSV)}, "
          f"{os.path.basename(INCIDENT_DEBUG_CSV)}")


# ══════════════════════════════════════════════════════════════════════════════
# SIMULATION FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def release_ambulances(current_time):
    """
    Free any ambulance whose busy_until has passed, and free any hospital bed
    whose assumed service time has elapsed. Emits RELEASE (ambulance) and
    HOSPITAL_RELEASE trace rows.
    """
    global _ambulances_df, _hospitals_df, _hospital_release_queue
    current_time = pd.to_datetime(current_time)
    released = []

    # ── Ambulances ─────────────────────────────────────────────────────────────
    for idx, row in _ambulances_df.iterrows():
        busy_until = row.get("busy_until", pd.NaT)
        if row["available"] is False and pd.notna(busy_until) and busy_until <= current_time:
            prev_req = str(row.get("current_request_id", ""))
            _ambulances_df.at[idx, "available"]          = True
            _ambulances_df.at[idx, "current_request_id"] = ""
            _ambulances_df.at[idx, "busy_until"]         = pd.NaT
            released.append(str(row["ambulance_id"]))
            print(f"    [RELEASE] {row['ambulance_id']} became AVAILABLE at {current_time}")
            log_ambulance_event(
                event_time=str(current_time), event_type="RELEASE",
                request_id=prev_req, ambulance_id=str(row["ambulance_id"]),
                ambulance_type=str(row["ambulance_type"]),
                prev_status="BUSY", new_status="AVAILABLE",
                dispatch_time="", eta="", scene="", transport="", offload="",
                mission="", busy_until=str(busy_until),
                als_c="", bls_c="", total_c="", rank="",
                reason="busy_until reached; unit returned to service",
            )

    # ── Hospital bed releases (service-time turnover) ─────────────────────────
    still_pending = []
    for rel_time, hosp_id, req_id in _hospital_release_queue:
        if pd.to_datetime(rel_time) <= current_time:
            _release_hospital_bed(hosp_id, req_id, current_time)
        else:
            still_pending.append((rel_time, hosp_id, req_id))
    _hospital_release_queue = still_pending

    return released


def _release_hospital_bed(hospital_id, request_id, current_time):
    """Decrement a hospital's load after its assumed service time; log HOSPITAL_RELEASE."""
    global _hospitals_df
    hi = _hospitals_df.index[_hospitals_df["hospital_id"] == str(hospital_id)].tolist()
    if not hi:
        return
    idx = hi[0]
    beds = max(_safe_int(_hospitals_df.at[idx, "beds"], 100), 1)
    prev_load = _safe_int(_hospitals_df.at[idx, "assigned_count"])
    new_load  = max(prev_load - 1, 0)
    prev_occ  = min(prev_load / beds, 1.0)
    new_occ   = min(new_load / beds, 1.0)
    _hospitals_df.at[idx, "assigned_count"] = new_load
    if new_occ < HOSP_SATURATION_THRESHOLD:
        _hospitals_df.at[idx, "accepting_patients"] = True
    log_hospital_event(
        event_time=str(current_time), event_type="HOSPITAL_RELEASE",
        request_id=str(request_id), hospital_id=str(hospital_id),
        hospital_name=str(_hospitals_df.at[idx, "facility_name"]),
        prev_occ=round(prev_occ, 3), new_occ=round(new_occ, 3),
        capacity=beds, load=new_load, transport_min="", distance_km="",
        is_saturated=new_occ >= HOSP_SATURATION_THRESHOLD,
        reason="assumed service time elapsed; bed freed",
    )


def get_next_batch(max_batch_size=None):
    """
    Return the next batch of incidents to process.

    NEW: waiting-queue-first ordering. Incidents that were requeued in a prior
    batch (status still PENDING, in_waiting_queue=True) are returned FIRST,
    ahead of the fresh arrivals from the earliest remaining minute_bucket, so
    waiters get priority. Ambulances are released up to the batch time before
    the batch is handed out.
    """
    pending = _requests_df[_requests_df["status"] == "PENDING"].copy()
    if pending.empty:
        return []

    waiters = pending[pending["in_waiting_queue"] == True].copy()
    fresh   = pending[pending["in_waiting_queue"] == False].copy()

    # Batch time = earliest fresh arrival if any, else "now" advances to the
    # earliest waiter bucket (so a trailing all-waiting queue still drains).
    if not fresh.empty:
        next_minute = fresh["minute_bucket"].min()
        fresh_batch = fresh[fresh["minute_bucket"] == next_minute].copy()
    else:
        # Waiting-queue-only batch: advance the clock to the NEXT time an
        # ambulance actually frees up (earliest busy_until). Without this the
        # clock would sit at the waiters' arrival minute forever and they'd
        # churn with wait=0. If nothing is busy, there's nothing to wait for.
        busy = _ambulances_df[_ambulances_df["available"] == False]
        future = busy["busy_until"].dropna()
        if future.empty:
            return []  # no fresh arrivals and nothing will free up -> caller finalizes
        next_minute = pd.to_datetime(future.min())
        fresh_batch = fresh.iloc[0:0].copy()

    release_ambulances(next_minute)

    # waiters first, then fresh arrivals for this minute
    batch_df = pd.concat([waiters, fresh_batch], ignore_index=False)
    if max_batch_size is not None:
        batch_df = batch_df.head(int(max_batch_size))

    def _row(r):
        return {
            "request_id":        str(r["request_id"]),
            "incident_datetime": str(r["incident_datetime"]),
            "minute_bucket":     str(next_minute),   # the batch time we process at
            "orig_minute_bucket": str(r["minute_bucket"]),
            "call_type":         str(r["call_type"]),
            "severity_level":    _safe_float(r.get("severity_level", 5)),
            "borough":           str(r["borough"]),
            "lat":               _safe_float(r["lat"]),
            "lon":               _safe_float(r["lon"]),
            "als_required":      bool(r["als_required"]),
            "times_requeued":    _safe_int(r.get("times_requeued", 0)),
            "is_waiter":         bool(r.get("in_waiting_queue", False)),
        }

    return [_row(r) for _, r in batch_df.iterrows()]


def any_ambulance_busy():
    """True if at least one ambulance is currently BUSY (will free up later)."""
    return bool((_ambulances_df["available"] == False).any())


def requeue_incident(request_id, batch_time, reason="no suitable unit available"):
    """
    Keep an incident PENDING and mark it for retry next batch (waiting queue).
    Increments times_requeued, updates wait_minutes, logs a REQUEUED trace row.
    Returns the updated (times_requeued, wait_minutes).
    """
    global _requests_df
    ri = _requests_df.index[_requests_df["request_id"] == str(request_id)].tolist()
    if not ri:
        return (0, 0.0)
    idx = ri[0]
    _requests_df.at[idx, "status"]          = "PENDING"
    _requests_df.at[idx, "in_waiting_queue"] = True
    _requests_df.at[idx, "times_requeued"]  = _safe_int(_requests_df.at[idx, "times_requeued"]) + 1

    orig = _requests_df.at[idx, "incident_datetime"]
    bt   = pd.to_datetime(batch_time)
    wait = max((bt - orig).total_seconds() / 60.0, 0.0)
    _requests_df.at[idx, "wait_minutes"] = round(wait, 2)

    n = _safe_int(_requests_df.at[idx, "times_requeued"])
    print(f"    [REQUEUE] INC {request_id} waited {wait:.1f} min so far (requeued x{n})")
    log_ambulance_event(
        event_time=str(bt), event_type="REQUEUED",
        request_id=str(request_id), ambulance_id="", ambulance_type="",
        prev_status="PENDING", new_status="PENDING",
        dispatch_time="", eta="", scene="", transport="", offload="",
        mission="", busy_until="",
        als_c="", bls_c="", total_c="", rank="",
        reason=f"{reason}; waited {round(wait,1)}min; requeued x{n}",
    )
    return (n, round(wait, 2))


def clear_waiting_flag(request_id):
    """Called when a waiter is finally served — take it out of the waiting queue."""
    ri = _requests_df.index[_requests_df["request_id"] == str(request_id)].tolist()
    if ri:
        _requests_df.at[ri[0], "in_waiting_queue"] = False


def set_wait_minutes(request_id, batch_time):
    """Record final wait (arrival -> dispatch batch time) for a served incident."""
    ri = _requests_df.index[_requests_df["request_id"] == str(request_id)].tolist()
    if not ri:
        return 0.0
    idx = ri[0]
    orig = _requests_df.at[idx, "incident_datetime"]
    wait = max((pd.to_datetime(batch_time) - orig).total_seconds() / 60.0, 0.0)
    _requests_df.at[idx, "wait_minutes"] = round(wait, 2)
    return round(wait, 2)


def get_incident_queue_stats(request_id):
    ri = _requests_df.index[_requests_df["request_id"] == str(request_id)].tolist()
    if not ri:
        return {"times_requeued": 0, "wait_minutes": 0.0}
    idx = ri[0]
    return {
        "times_requeued": _safe_int(_requests_df.at[idx, "times_requeued"]),
        "wait_minutes":   _safe_float(_requests_df.at[idx, "wait_minutes"]),
    }


def get_system_snapshot():
    return {
        "pending_requests":     int((_requests_df["status"] == "PENDING").sum()),
        "waiting_queue":        int((_requests_df["in_waiting_queue"] == True).sum()),
        "done_requests":        int((_requests_df["status"] == "DONE").sum()),
        "failed_requests":      int(_requests_df["status"].astype(str).str.startswith("FAILED").sum()),
        "available_ambulances": int((_ambulances_df["available"] == True).sum()),
        "busy_ambulances":      int((_ambulances_df["available"] == False).sum()),
        "closed_hospitals":     int((_hospitals_df["accepting_patients"] == False).sum()),
    }


def get_available_ambulances(inc_lat, inc_lon, borough, als_required=False, limit=12):
    avail = _ambulances_df[_ambulances_df["available"] == True].copy()
    out   = []
    for _, a in avail.iterrows():
        # Use centralized routing (OSRM via routing.get_route) and apply
        # the global TRAFFIC_MULTIPLIER here so all strategies share ETAs.
        try:
            eta_raw, d_km, src = routing.get_route(a["lat"], a["lon"], inc_lat, inc_lon, borough)
        except Exception:
            eta_raw, d_km = eta_minutes(a["lat"], a["lon"], inc_lat, inc_lon, borough)
            src = "haversine_fallback"
        eta = round(float(eta_raw) * TRAFFIC_MULTIPLIER, 2)
        is_als    = str(a["ambulance_type"]).upper() == "ALS"
        out.append({
            "ambulance_id":   str(a["ambulance_id"]),
            "ambulance_type": str(a["ambulance_type"]),
            "borough":        str(a["borough"]),
            "lat":            _safe_float(a["lat"]),
            "lon":            _safe_float(a["lon"]),
            "eta_minutes":    eta,
            "distance_km":    d_km,
            "route_source":   src,
            "dispatch_count": _safe_int(a.get("dispatch_count", 0)),
            "is_als":         is_als,
        })

    if als_required:
        als_list = sorted([a for a in out if a["is_als"]],     key=lambda x: x["eta_minutes"])
        bls_list = sorted([a for a in out if not a["is_als"]], key=lambda x: x["eta_minutes"])
        out = als_list + bls_list
    else:
        out = sorted(out, key=lambda x: x["eta_minutes"])

    return out[:limit]


def dispatch_ambulance(ambulance_id, request_id):
    global _ambulances_df, _requests_df
    ai = _ambulances_df.index[_ambulances_df["ambulance_id"] == str(ambulance_id)].tolist()
    ri = _requests_df.index[_requests_df["request_id"]   == str(request_id)].tolist()

    if not ai: return {"success": False, "error": f"Ambulance not found: {ambulance_id}"}
    if not ri: return {"success": False, "error": f"Request not found: {request_id}"}

    idx_a, idx_r = ai[0], ri[0]
    if not bool(_ambulances_df.at[idx_a, "available"]):
        return {"success": False, "error": f"Ambulance already busy: {ambulance_id}"}

    _ambulances_df.at[idx_a, "available"]          = False
    _ambulances_df.at[idx_a, "current_request_id"] = str(request_id)
    _ambulances_df.at[idx_a, "dispatch_count"]     = _safe_int(_ambulances_df.at[idx_a, "dispatch_count"]) + 1
    _requests_df.at[idx_r, "status"]               = "DISPATCHED"
    _requests_df.at[idx_r, "in_waiting_queue"]     = False
    return {"success": True}


def get_available_hospitals(inc_lat, inc_lon, borough, limit=12):
    accepting = _hospitals_df[_hospitals_df["accepting_patients"] == True].copy()
    out = []
    for _, h in accepting.iterrows():
        try:
            eta_raw, d_km, src = routing.get_route(inc_lat, inc_lon, h["lat"], h["lon"], borough)
        except Exception:
            eta_raw, d_km = eta_minutes(inc_lat, inc_lon, h["lat"], h["lon"], borough)
            src = "haversine_fallback"
        eta = round(float(eta_raw) * TRAFFIC_MULTIPLIER, 2)
        beds        = max(_safe_int(h.get("beds", 100)), 1)
        assigned    = _safe_int(h.get("assigned_count", 0))
        occ_ratio   = min(assigned / beds, 1.0)
        is_saturated = occ_ratio >= HOSP_SATURATION_THRESHOLD
        out.append({
            "hospital_id":       str(h["hospital_id"]),
            "name":              str(h.get("facility_name", "")),
            "borough":           str(h.get("borough", "")),
            "trauma":            str(h.get("trauma", "NONE")),
            "beds":              beds,
            "assigned_count":    assigned,
            "occ_ratio":         round(occ_ratio, 3),
            "is_saturated":      is_saturated,
            "transport_minutes": eta,
            "distance_km":       d_km,
            "route_source":      src,
        })

    ok  = sorted([h for h in out if not h["is_saturated"]], key=lambda x: x["transport_minutes"])
    sat = sorted([h for h in out if h["is_saturated"]],     key=lambda x: x["transport_minutes"])
    return (ok + sat)[:limit]


def assign_hospital(hospital_id, request_id, current_time=None, transport_min=None, distance_km=None):
    """
    Assign a patient to a hospital: bump occupancy, log ASSIGN_PATIENT, and
    schedule a HOSPITAL_RELEASE after the assumed service time.
    Returns occupancy before/after so the caller can record it.
    """
    global _hospitals_df, _hospital_release_queue
    hi = _hospitals_df.index[_hospitals_df["hospital_id"] == str(hospital_id)].tolist()
    if not hi:
        return {"success": False, "error": f"Hospital not found: {hospital_id}"}

    idx_h = hi[0]
    beds      = max(_safe_int(_hospitals_df.at[idx_h, "beds"], 100), 1)
    prev_load = _safe_int(_hospitals_df.at[idx_h, "assigned_count"])
    prev_occ  = min(prev_load / beds, 1.0)

    new_load = prev_load + 1
    _hospitals_df.at[idx_h, "assigned_count"] = new_load
    new_occ  = min(new_load / beds, 1.0)
    if new_occ >= HOSP_SATURATION_THRESHOLD:
        _hospitals_df.at[idx_h, "accepting_patients"] = False

    log_hospital_event(
        event_time=str(current_time) if current_time is not None else "",
        event_type="ASSIGN_PATIENT",
        request_id=str(request_id), hospital_id=str(hospital_id),
        hospital_name=str(_hospitals_df.at[idx_h, "facility_name"]),
        prev_occ=round(prev_occ, 3), new_occ=round(new_occ, 3),
        capacity=beds, load=new_load,
        transport_min=transport_min if transport_min is not None else "",
        distance_km=distance_km if distance_km is not None else "",
        is_saturated=new_occ >= HOSP_SATURATION_THRESHOLD,
        reason="patient assigned",
    )

    # schedule the bed release after the assumed service time
    if current_time is not None:
        rel_time = pd.to_datetime(current_time) + timedelta(minutes=HOSPITAL_SERVICE_MIN)
        _hospital_release_queue.append((rel_time, str(hospital_id), str(request_id)))

    return {"success": True, "occ_ratio": new_occ,
            "occ_before": round(prev_occ, 3), "occ_after": round(new_occ, 3)}


def complete_request(request_id, ambulance_id, current_time,
                     eta_to_scene_min, scene_min, transport_min,
                     offload_min, total_distance_km):
    global _requests_df, _ambulances_df
    ri = _requests_df.index[_requests_df["request_id"]   == str(request_id)].tolist()
    ai = _ambulances_df.index[_ambulances_df["ambulance_id"] == str(ambulance_id)].tolist()

    if not ri or not ai:
        return {"success": False, "error": "Request or ambulance not found"}

    mission_min  = float(eta_to_scene_min) + float(scene_min) + float(transport_min) + float(offload_min)
    current_time = pd.to_datetime(current_time)
    busy_until   = current_time + timedelta(minutes=mission_min)

    idx_r, idx_a = ri[0], ai[0]
    _requests_df.at[idx_r, "status"]              = "DONE"
    _requests_df.at[idx_r, "in_waiting_queue"]    = False
    _ambulances_df.at[idx_a, "busy_until"]        = busy_until
    _ambulances_df.at[idx_a, "total_busy_minutes"] += mission_min
    _ambulances_df.at[idx_a, "total_distance_km"]  += float(total_distance_km)
    return {"success": True, "busy_until": str(busy_until),
            "mission_minutes": round(mission_min, 2),
            "dispatch_time": str(current_time)}


def fail_request(request_id, reason):
    """
    TERMINAL failure. With the queueing model this should be called only when
    an incident can never be served (no ambulance is busy, so none will free).
    """
    global _requests_df
    ri = _requests_df.index[_requests_df["request_id"] == str(request_id)].tolist()
    if ri:
        _requests_df.at[ri[0], "status"] = f"FAILED_{reason}"
        _requests_df.at[ri[0], "in_waiting_queue"] = False
    return {"success": True, "reason": reason}


def get_all_pending():
    """Return request_ids still PENDING (used at end-of-sim to finalize failures)."""
    return _requests_df[_requests_df["status"] == "PENDING"]["request_id"].astype(str).tolist()


def finalize_wait_for_unserved(sim_end_time):
    """Set wait_minutes for any never-served incident to (end - arrival)."""
    global _requests_df
    end = pd.to_datetime(sim_end_time)
    mask = _requests_df["status"].astype(str).str.startswith("FAILED") | (_requests_df["status"] == "PENDING")
    for idx in _requests_df.index[mask]:
        orig = _requests_df.at[idx, "incident_datetime"]
        _requests_df.at[idx, "wait_minutes"] = round(max((end - orig).total_seconds() / 60.0, 0.0), 2)


# ══════════════════════════════════════════════════════════════════════════════
# TRACE-FILE WRITERS
# ══════════════════════════════════════════════════════════════════════════════

def log_ambulance_event(event_time, event_type, request_id, ambulance_id,
                        ambulance_type, prev_status, new_status, dispatch_time,
                        eta, scene, transport, offload, mission, busy_until,
                        als_c, bls_c, total_c, rank, reason):
    if not AMB_TIMELINE_CSV:
        return
    _append_csv(AMB_TIMELINE_CSV, {
        "event_time": event_time, "event_type": event_type,
        "request_id": request_id, "ambulance_id": ambulance_id,
        "ambulance_type": ambulance_type, "previous_status": prev_status,
        "new_status": new_status, "dispatch_time": dispatch_time,
        "eta_minutes": eta, "scene_time_min": scene,
        "transport_time_min": transport, "offload_time_min": offload,
        "mission_time_min": mission, "busy_until": busy_until,
        "available_als_count": als_c, "available_bls_count": bls_c,
        "available_total_count": total_c, "chosen_rank": rank, "reason": reason,
    }, AMB_TIMELINE_FIELDS)


def log_hospital_event(event_time, event_type, request_id, hospital_id,
                       hospital_name, prev_occ, new_occ, capacity, load,
                       transport_min, distance_km, is_saturated, reason):
    if not HOSP_TIMELINE_CSV:
        return
    _append_csv(HOSP_TIMELINE_CSV, {
        "event_time": event_time, "event_type": event_type,
        "request_id": request_id, "hospital_id": hospital_id,
        "hospital_name": hospital_name,
        "previous_occupancy_ratio": prev_occ, "new_occupancy_ratio": new_occ,
        "capacity": capacity, "current_load": load,
        "transport_time_min": transport_min, "distance_km": distance_km,
        "is_saturated": is_saturated, "reason": reason,
    }, HOSP_TIMELINE_FIELDS)


def log_incident_debug(row):
    if not INCIDENT_DEBUG_CSV:
        return
    _append_csv(INCIDENT_DEBUG_CSV, row, INCIDENT_DEBUG_FIELDS)


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT FUNCTIONS (results / decisions — unchanged public behaviour)
# ══════════════════════════════════════════════════════════════════════════════

def save_decision(row):
    _append_csv(DECISIONS_CSV, row)


def save_result(row):
    row["saved_at"] = row.get("saved_at", datetime.now().isoformat())
    _append_csv(RESULTS_CSV, row, RESULT_FIELDS)


def save_failed_result(request_id, batch_number, reason, incident, context=None, mode="unknown"):
    """
    Save a failed dispatch result.
    mode parameter MUST be passed by the caller (greedy, random, llm_cot, etc.)
    """
    context = context or {}
    stats = get_incident_queue_stats(request_id)
    row = {
        "request_id":               str(request_id),
        "batch_number":             batch_number,
        "mode":                     mode,
        "status":                   f"FAILED_{reason}",
        "incident_datetime":        incident.get("incident_datetime", ""),
        "minute_bucket":            incident.get("minute_bucket", ""),
        "call_type":                incident.get("call_type", ""),
        "severity_level":           incident.get("severity_level", ""),
        "borough":                  incident.get("borough", ""),
        "als_required":             incident.get("als_required", ""),
        "failure_reason":           reason,
        "fallback_used":            context.get("fallback_used", False),
        "llm_invalid_json":         context.get("llm_invalid_json", False),
        "candidate_als_available":  context.get("candidate_als_available", False),
        "candidate_bls_available":  context.get("candidate_bls_available", False),
        "num_available_ambulances": context.get("num_available_ambulances", 0),
        "num_available_als":        context.get("num_available_als", 0),
        "num_available_bls":        context.get("num_available_bls", 0),
        "num_available_hospitals":  context.get("num_available_hospitals", 0),
        "times_requeued":           stats["times_requeued"],
        "wait_minutes":             stats["wait_minutes"],
    }
    save_result(row)