"""
baselines.py — Greedy and Random EMS Dispatch Baselines (queueing edition)
==========================================================================
RUN:
  python baselines.py greedy scenarios/S1_normal.csv
  python baselines.py random  scenarios/S1_normal.csv

What changed vs the previous version
------------------------------------
- Queueing: an incident with no suitable unit is NOT failed immediately. It is
  requeued (server.requeue_incident) and retried on later batches. It only
  becomes FAILED_NO_AMBULANCE at the very end, and only if no ambulance is
  busy (nothing will ever free up). See server.py point #7.
- ALS->BLS fallback: if als_required and no ALS is free but a BLS is, we
  dispatch the BLS, set als_bls_match=False / fallback_used=True, and log a
  BLS_FALLBACK_FOR_ALS row — instead of failing.
- Trace logging: every DISPATCH / RELEASE / REQUEUED / fallback / hospital
  event is written to the three trace CSVs by server.py. Each incident also
  gets one incident_debug row explaining exactly what happened.
- Scenario/strategy identity is set on server so trace files are named
  ambulance_timeline_<scenario>_<strategy>.csv etc.
"""

import os, sys, random
from datetime import datetime
import pandas as pd
import server

SCENE_TIME_MIN   = 25.0
OFFLOAD_TIME_MIN = 12.0
SEP = "=" * 80

FALLBACK_REASON = ("ALS required but no ALS unit available; "
                   "BLS dispatched as operational fallback.")

# ── Scenario -> (ambulances_csv, hospitals_csv) overrides ──────────────────────
SCENARIO_FILE_OVERRIDES = {
    "S2_als_scarcity":        {"ambulances": "S2_ambulances.csv"},
    "S3_hospital_congestion": {"hospitals": "S3_hospitals.csv"},
    "S7_cascading_failure":   {"ambulances": "S2_ambulances.csv", "hospitals": "S3_hospitals.csv"},
}


def _resolve_scenario_files(dataset_path, scenario_dir):
    name = os.path.basename(dataset_path).replace(".csv", "")
    overrides = SCENARIO_FILE_OVERRIDES.get(name, {})
    base_dir = os.path.dirname(scenario_dir)
    amb_path  = os.path.join(scenario_dir, overrides["ambulances"]) if "ambulances" in overrides \
                else os.path.join(base_dir, "ambulances.csv")
    hosp_path = os.path.join(scenario_dir, overrides["hospitals"]) if "hospitals" in overrides \
                else os.path.join(base_dir, "hospitals.csv")
    if not os.path.exists(amb_path):
        raise FileNotFoundError(f"Expected ambulance file not found: {amb_path}")
    if not os.path.exists(hosp_path):
        raise FileNotFoundError(f"Expected hospital file not found: {hosp_path}")
    return amb_path, hosp_path


# ── Triage ─────────────────────────────────────────────────────────────────────
# Data coding: als_required=True first, then LOWER severity_level = MORE urgent.

def greedy_triage(batch):
    return [str(i["request_id"]) for i in sorted(
        batch,
        key=lambda x: (0 if x["als_required"] else 1,
                       float(x["severity_level"]) if x["severity_level"] else 9.0)
    )]

def random_triage(batch):
    ids = [str(i["request_id"]) for i in batch]
    random.shuffle(ids)
    return ids


# ── Ambulance selection (candidate list is already ALS-first from server) ──────

def greedy_ambulance(ambulances, als_required):
    if not ambulances: return None
    if als_required:
        als = [a for a in ambulances if a["is_als"]]
        if als: return min(als, key=lambda x: x["eta_minutes"])
    return min(ambulances, key=lambda x: x["eta_minutes"])

def random_ambulance(ambulances, als_required):
    if not ambulances: return None
    if als_required:
        als = [a for a in ambulances if a["is_als"]]
        if als: return random.choice(als)
    return random.choice(ambulances)


# ── Hospital selection ─────────────────────────────────────────────────────────

def greedy_hospital(hospitals):
    if not hospitals: return None
    pool = [h for h in hospitals if not h["is_saturated"]] or hospitals
    return min(pool, key=lambda x: x["transport_minutes"])

def random_hospital(hospitals):
    return random.choice(hospitals) if hospitals else None


# ── Debug-row helper ───────────────────────────────────────────────────────────

def _debug_row(incident, batch_number, status, **kw):
    stats = server.get_incident_queue_stats(str(incident["request_id"]))
    row = {
        "request_id": str(incident["request_id"]),
        "incident_datetime": incident.get("incident_datetime", ""),
        "minute_bucket": incident.get("orig_minute_bucket", incident.get("minute_bucket", "")),
        "processed_time": incident.get("minute_bucket", ""),
        "batch_number": batch_number,
        "call_type": incident.get("call_type", ""),
        "severity_level": incident.get("severity_level", ""),
        "borough": incident.get("borough", ""),
        "als_required": incident.get("als_required", ""),
        "status": status,
        "chosen_ambulance_id": kw.get("amb_id", ""),
        "chosen_ambulance_type": kw.get("amb_type", ""),
        "ambulance_eta_min": kw.get("eta", ""),
        "ambulance_busy_until": kw.get("busy_until", ""),
        "als_bls_match": kw.get("als_match", ""),
        "fallback_used": kw.get("fallback_used", False),
        "fallback_reason": kw.get("fallback_reason", ""),
        "chosen_hospital_id": kw.get("hosp_id", ""),
        "chosen_hospital_name": kw.get("hosp_name", ""),
        "hospital_occupancy_before": kw.get("occ_before", ""),
        "hospital_occupancy_after": kw.get("occ_after", ""),
        "transport_time_min": kw.get("transport", ""),
        "mission_time_min": kw.get("mission", ""),
        "failure_reason": kw.get("failure_reason", ""),
        "available_als_count": kw.get("n_als", ""),
        "available_bls_count": kw.get("n_bls", ""),
        "available_total_count": kw.get("n_ambs", ""),
        "available_hospital_count": kw.get("n_hosps", ""),
        "times_requeued": stats["times_requeued"],
        "wait_minutes": stats["wait_minutes"],
        "decision_summary": kw.get("summary", ""),
    }
    server.log_incident_debug(row)


# ── Main loop ──────────────────────────────────────────────────────────────────

def run_baseline(mode, dataset_path, seed=42):
    assert mode in ("greedy", "random")
    random.seed(seed)

    _dir          = os.path.dirname(os.path.abspath(__file__))
    _abs_path     = os.path.join(_dir, dataset_path) if not os.path.isabs(dataset_path) else dataset_path
    _scenario_dir = os.path.dirname(_abs_path)
    _name         = os.path.basename(dataset_path).replace(".csv", "")

    server.SCENARIO_NAME = _name
    server.STRATEGY_NAME = mode
    server.REQUESTS_CSV  = _abs_path
    server.RESULTS_CSV   = os.path.join(_scenario_dir, f"results_{_name}_{mode}.csv")
    server.DECISIONS_CSV = os.path.join(_scenario_dir, f"decisions_{_name}_{mode}.csv")

    amb_path, hosp_path = _resolve_scenario_files(_abs_path, _scenario_dir)
    server.AMBULANCES_CSV = amb_path
    server.HOSPITALS_CSV  = hosp_path
    server.TRAFFIC_MULTIPLIER = 1.4 if _name in ("S6_traffic_disruption", "S7_cascading_failure") else 1.0

    server.init(clear_outputs=True)

    print(SEP)
    print(f"  EMS BASELINE — {mode.upper()}")
    print(f"  Dataset      : {dataset_path}")
    print(f"  Ambulances   : {os.path.basename(amb_path)}")
    print(f"  Hospitals    : {os.path.basename(hosp_path)}")
    print(f"  Results      : results_{_name}_{mode}.csv")
    print(SEP)

    triage_fn = greedy_triage    if mode == "greedy" else random_triage
    amb_fn    = greedy_ambulance  if mode == "greedy" else random_ambulance
    hosp_fn   = greedy_hospital   if mode == "greedy" else random_hospital

    processed = failed = als_mismatch = requeued_total = batch_number = 0
    last_batch_time = None

    while True:
        batch = server.get_next_batch()
        if not batch:
            break

        batch_number += 1
        current_time  = batch[0]["minute_bucket"]   # batch processing time
        last_batch_time = current_time
        print(f"\n{'-'*80}")
        print(f"  [TIME] {current_time}  |  BATCH {batch_number}  |  incidents={len(batch)}")
        print(f"{'-'*80}")

        priority_order = triage_fn(batch)
        ordered_batch  = sorted(batch,
            key=lambda x: priority_order.index(str(x["request_id"]))
            if str(x["request_id"]) in priority_order else 999)
        print(f"  [TRIAGE] {priority_order}")

        for incident in ordered_batch:
            rid = str(incident["request_id"])
            tag = "(waiter)" if incident.get("is_waiter") else ""
            print(f"\n  → INC {rid} {tag} | {incident['call_type']} | "
                  f"sev={incident['severity_level']} | "
                  f"{incident['borough']} | ALS={incident['als_required']}")

            # ── Ambulance candidates ────────────────────────────────────────────
            ambulances = server.get_available_ambulances(
                inc_lat=incident["lat"], inc_lon=incident["lon"],
                borough=incident["borough"],
                als_required=incident["als_required"], limit=12)

            n_ambs = len(ambulances)
            n_als  = sum(1 for a in ambulances if a["is_als"])
            n_bls  = n_ambs - n_als
            print(f"    [AMB_CANDIDATES] ALS={n_als} BLS={n_bls} total={n_ambs}")
            ctx = {"candidate_als_available": n_als > 0,
                   "candidate_bls_available": n_bls > 0,
                   "num_available_ambulances": n_ambs,
                   "num_available_als": n_als,
                   "num_available_bls": n_bls}

            # ── No unit at all -> REQUEUE (not fail) ────────────────────────────
            if not ambulances:
                server.requeue_incident(rid, current_time, "no ambulance available")
                requeued_total += 1
                _debug_row(incident, batch_number, "PENDING_REQUEUED",
                           n_als=n_als, n_bls=n_bls, n_ambs=n_ambs,
                           summary="No ambulance available; requeued for next batch.")
                continue

            amb = amb_fn(ambulances, incident["als_required"])
            if amb is None:
                server.requeue_incident(rid, current_time, "no selectable unit")
                requeued_total += 1
                _debug_row(incident, batch_number, "PENDING_REQUEUED",
                           n_als=n_als, n_bls=n_bls, n_ambs=n_ambs,
                           summary="Selector returned no unit; requeued.")
                continue

            # ── ALS -> BLS fallback bookkeeping ─────────────────────────────────
            is_fallback = bool(incident["als_required"] and amb["ambulance_type"].upper() != "ALS")

            dispatch_resp = server.dispatch_ambulance(amb["ambulance_id"], rid)
            if not dispatch_resp.get("success"):
                print(f"    [AMB] ✗ {dispatch_resp.get('error')}")
                server.requeue_incident(rid, current_time, "dispatch race; unit taken")
                requeued_total += 1
                _debug_row(incident, batch_number, "PENDING_REQUEUED",
                           n_als=n_als, n_bls=n_bls, n_ambs=n_ambs,
                           summary=f"Dispatch failed ({dispatch_resp.get('error')}); requeued.")
                continue

            server.clear_waiting_flag(rid)
            als_match = (not incident["als_required"]) or (amb["ambulance_type"].upper() == "ALS")
            if not als_match:
                als_mismatch += 1

            # DISPATCH trace row
            chosen_rank = next((i for i, a in enumerate(ambulances)
                                if a["ambulance_id"] == amb["ambulance_id"]), "")
            server.log_ambulance_event(
                event_time=str(current_time), event_type="DISPATCH",
                request_id=rid, ambulance_id=amb["ambulance_id"],
                ambulance_type=amb["ambulance_type"],
                prev_status="AVAILABLE", new_status="BUSY",
                dispatch_time=str(current_time), eta=amb["eta_minutes"],
                scene=SCENE_TIME_MIN, transport="", offload=OFFLOAD_TIME_MIN,
                mission="", busy_until="",
                als_c=n_als, bls_c=n_bls, total_c=n_ambs, rank=chosen_rank,
                reason=f"{mode}_ambulance chosen by ETA",
            )
            if is_fallback:
                print(f"    [FALLBACK] ALS required but BLS used ({amb['ambulance_id']})")
                server.log_ambulance_event(
                    event_time=str(current_time), event_type="BLS_FALLBACK_FOR_ALS",
                    request_id=rid, ambulance_id=amb["ambulance_id"],
                    ambulance_type=amb["ambulance_type"],
                    prev_status="AVAILABLE", new_status="BUSY",
                    dispatch_time=str(current_time), eta=amb["eta_minutes"],
                    scene=SCENE_TIME_MIN, transport="", offload=OFFLOAD_TIME_MIN,
                    mission="", busy_until="",
                    als_c=n_als, bls_c=n_bls, total_c=n_ambs, rank=chosen_rank,
                    reason=FALLBACK_REASON,
                )
            print(f"    [DISPATCH] {amb['ambulance_id']} ({amb['ambulance_type']}) "
                  f"dispatch_time={current_time}  ETA={amb['eta_minutes']}min  ALS_match={als_match}")

            # ── Hospital ────────────────────────────────────────────────────────
            hospitals = server.get_available_hospitals(
                inc_lat=incident["lat"], inc_lon=incident["lon"],
                borough=incident["borough"], limit=12)
            n_hosps = len(hospitals)

            if not hospitals:
                print("    [FAIL] No hospital available")
                server.log_hospital_event(
                    event_time=str(current_time), event_type="NO_HOSPITAL",
                    request_id=rid, hospital_id="", hospital_name="",
                    prev_occ="", new_occ="", capacity="", load="",
                    transport_min="", distance_km="", is_saturated="",
                    reason="no accepting hospital")
                server.fail_request(rid, "NO_HOSPITAL")
                server.save_failed_result(rid, batch_number, "NO_HOSPITAL", incident,
                    {**ctx, "num_available_hospitals": 0}, mode=mode)
                _debug_row(incident, batch_number, "FAILED_NO_HOSPITAL",
                           amb_id=amb["ambulance_id"], amb_type=amb["ambulance_type"],
                           eta=amb["eta_minutes"], als_match=als_match,
                           fallback_used=is_fallback,
                           fallback_reason=FALLBACK_REASON if is_fallback else "",
                           n_als=n_als, n_bls=n_bls, n_ambs=n_ambs, n_hosps=0,
                           failure_reason="NO_HOSPITAL",
                           summary="Ambulance dispatched but no hospital accepting.")
                failed += 1
                continue

            hosp = hosp_fn(hospitals)

            assign = server.assign_hospital(
                hosp["hospital_id"], rid, current_time=current_time,
                transport_min=hosp["transport_minutes"], distance_km=hosp["distance_km"])
            occ_before = assign.get("occ_before", hosp["occ_ratio"])
            occ_after  = assign.get("occ_after", hosp["occ_ratio"])
            print(f"    [HOSPITAL] {hosp['hospital_id']} ({hosp['name'][:25]}) "
                  f"occ {occ_before:.0%}→{occ_after:.0%}  transport={hosp['transport_minutes']}min")

            # Use the batch/dispatch time (`current_time`) when scheduling
            # the ambulance busy period so `busy_until` reflects the actual
            # dispatch moment rather than the incident arrival time.
            complete = server.complete_request(
                request_id=rid, ambulance_id=amb["ambulance_id"],
                current_time=current_time,
                eta_to_scene_min=amb["eta_minutes"],
                scene_min=SCENE_TIME_MIN,
                transport_min=hosp["transport_minutes"],
                offload_min=OFFLOAD_TIME_MIN,
                total_distance_km=amb["distance_km"] + hosp["distance_km"])

            wait_min = server.set_wait_minutes(rid, current_time)
            stats = server.get_incident_queue_stats(rid)

            # backfill mission/busy_until onto the DISPATCH picture via a summary row
            server.log_ambulance_event(
                event_time=str(current_time), event_type="DISPATCH_COMPLETE",
                request_id=rid, ambulance_id=amb["ambulance_id"],
                ambulance_type=amb["ambulance_type"],
                prev_status="BUSY", new_status="BUSY",
                dispatch_time=str(complete.get("dispatch_time", "")),
                eta=amb["eta_minutes"], scene=SCENE_TIME_MIN,
                transport=hosp["transport_minutes"], offload=OFFLOAD_TIME_MIN,
                mission=complete.get("mission_minutes", ""),
                busy_until=complete.get("busy_until", ""),
                als_c=n_als, bls_c=n_bls, total_c=n_ambs, rank=chosen_rank,
                reason="mission scheduled; busy_until set",
            )

            server.save_result({
                "request_id": rid, "batch_number": batch_number,
                "mode": mode, "status": "DONE",
                "incident_datetime": incident["incident_datetime"],
                "minute_bucket": incident.get("orig_minute_bucket", incident["minute_bucket"]),
                "call_type": incident["call_type"],
                "severity_level": incident["severity_level"],
                "borough": incident["borough"],
                "als_required": incident["als_required"],
                "ambulance_id": amb["ambulance_id"],
                "ambulance_type": amb["ambulance_type"],
                "ambulance_borough": amb["borough"],
                "eta_minutes": amb["eta_minutes"],
                "distance_to_scene_km": amb["distance_km"],
                "als_bls_match": als_match,
                "hospital_id": hosp["hospital_id"],
                "hospital_name": hosp["name"],
                "hospital_borough": hosp["borough"],
                "hospital_occ_ratio": occ_after,
                "t_transport_min": hosp["transport_minutes"],
                "hospital_distance_km": hosp["distance_km"],
                "t_scene_min": SCENE_TIME_MIN,
                "t_offload_min": OFFLOAD_TIME_MIN,
                "t_mission_min": complete.get("mission_minutes", ""),
                "busy_until": complete.get("busy_until", ""),
                "fallback_used": is_fallback, "llm_invalid_json": False,
                "candidate_als_available": n_als > 0,
                "candidate_bls_available": n_bls > 0,
                "num_available_ambulances": n_ambs,
                "num_available_als": n_als, "num_available_bls": n_bls,
                "num_available_hospitals": n_hosps,
                "triage_reasoning": f"{mode}_triage (als-first, lower-severity-first)",
                "logistics_reasoning": (FALLBACK_REASON if is_fallback else f"{mode}_ambulance"),
                "hospital_reasoning": f"{mode}_hospital",
                "failure_reason": "",
                "times_requeued": stats["times_requeued"],
                "wait_minutes": stats["wait_minutes"],
                "saved_at": datetime.now().isoformat(),
            })

            _debug_row(incident, batch_number, "DONE",
                       amb_id=amb["ambulance_id"], amb_type=amb["ambulance_type"],
                       eta=amb["eta_minutes"], busy_until=complete.get("busy_until", ""),
                       als_match=als_match, fallback_used=is_fallback,
                       fallback_reason=FALLBACK_REASON if is_fallback else "",
                       hosp_id=hosp["hospital_id"], hosp_name=hosp["name"],
                       occ_before=occ_before, occ_after=occ_after,
                       transport=hosp["transport_minutes"],
                       mission=complete.get("mission_minutes", ""),
                       n_als=n_als, n_bls=n_bls, n_ambs=n_ambs, n_hosps=n_hosps,
                       summary=(f"Dispatched {amb['ambulance_type']} "
                                f"{'(BLS fallback) ' if is_fallback else ''}"
                                f"ETA={amb['eta_minutes']}min; hospital {hosp['hospital_id']} "
                                f"occ→{occ_after:.0%}; waited {wait_min:.1f}min."))
            processed += 1
            print(f"    [SAVE] ✓  wait={wait_min:.1f}min  requeued={stats['times_requeued']}")

        print(f"\n  [SNAP] {server.get_system_snapshot()}")

    # ── Terminal failure pass ──────────────────────────────────────────────────
    # Anything still PENDING after the loop can never be served (no batches left
    # and — by construction of the loop exit — no ambulance is busy to free up).
    server.finalize_wait_for_unserved(last_batch_time or datetime.now())
    for rid in server.get_all_pending():
        server.fail_request(rid, "NO_AMBULANCE")
        stats = server.get_incident_queue_stats(rid)
        server.log_ambulance_event(
            event_time=str(last_batch_time), event_type="NO_AMBULANCE",
            request_id=rid, ambulance_id="", ambulance_type="",
            prev_status="PENDING", new_status="FAILED_NO_AMBULANCE",
            dispatch_time="", eta="", scene="", transport="", offload="",
            mission="", busy_until="", als_c="", bls_c="", total_c="",
            rank="", reason="terminal: no unit will ever free up")
        server.save_failed_result(rid, batch_number, "NO_AMBULANCE",
            {"request_id": rid}, {}, mode=mode)
        failed += 1

    print(f"\n{SEP}")
    print(f"  FINISHED — {mode.upper()}")
    print(f"  Processed        : {processed}")
    print(f"  Failed (terminal): {failed}")
    print(f"  Requeue events   : {requeued_total}")
    print(f"  ALS mismatches   : {als_mismatch}")
    print(f"  Results          : {server.RESULTS_CSV}")
    print(SEP)
    return processed, failed, als_mismatch


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python baselines.py [greedy|random] <dataset.csv>")
        sys.exit(1)
    mode_arg    = sys.argv[1].lower().strip()
    dataset_arg = sys.argv[2].strip()
    if mode_arg not in ("greedy", "random"):
        print(f"Unknown mode: {mode_arg}")
        sys.exit(1)
    run_baseline(mode_arg, dataset_arg)