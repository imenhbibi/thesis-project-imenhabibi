"""
llm_agent.py — Pure LLM EMS Dispatch Agent
============================================
Pure LLM reasoning — no embedded clinical rules.
LLM receives incident + candidates and reasons freely.
ALS compliance is MEASURED as outcome, never enforced.

Uses Ollama (local) for inference and OSRM for road-accurate ETAs.

RUN:
  python llm_agent.py cot scenarios/S1_normal.csv

STRATEGY:
  cot — "think step by step" chain-of-thought only
"""

import asyncio
import json
import re
import sys
import os
import requests
from datetime import datetime

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

import server

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

OLLAMA_MODEL     = "llama3.2:latest"
OLLAMA_BASE      = "http://localhost:11434"
OSRM_BASE        = "http://localhost:5000"
SCENE_TIME_MIN   = 25.0
OFFLOAD_TIME_MIN = 12.0
TRAFFIC_MULTIPLIER = 1.0
SEP = "=" * 80

VALID_STRATEGIES = ("cot",)

# ── Scenario -> (ambulances_csv, hospitals_csv) overrides ──────────────────────
# Same issue as in baselines.py: server.py only loads AMBULANCES_CSV /
# HOSPITALS_CSV once in server.init(), and this file never overrode them,
# so S2's reduced ALS fleet and S3's preloaded hospital occupancy were never
# actually applied when running the LLM agents either.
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


# ══════════════════════════════════════════════════════════════════════════════
# OSRM ROUTING
# ══════════════════════════════════════════════════════════════════════════════

def osrm_eta(lat1, lon1, lat2, lon2, borough=""):
    """
    Get road-accurate ETA from OSRM.
    Falls back to Haversine if OSRM is unreachable.
    Returns (eta_minutes, distance_km)
    """
    try:
        url = (f"{OSRM_BASE}/route/v1/driving/"
               f"{lon1},{lat1};{lon2},{lat2}"
               f"?overview=false")
        resp = requests.get(url, timeout=2)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("code") == "Ok":
                route   = data["routes"][0]
                dist_km = round(route["distance"] / 1000.0, 3)
                eta_min = round(route["duration"] / 60.0 + 1.5, 2)
                return eta_min, dist_km
    except Exception:
        pass
    # Fall back to server's eta_minutes (which centralizes routing and applies
    # the configured `TRAFFIC_MULTIPLIER`). Do not re-apply any multiplier here.
    eta_min, dist_km = server.eta_minutes(lat1, lon1, lat2, lon2, borough)
    return eta_min, dist_km


def enrich_ambulances_osrm(ambulances, inc_lat, inc_lon, borough):
    """Replace Haversine ETAs with OSRM road ETAs for candidate ambulances."""
    for a in ambulances:
        eta, dist = osrm_eta(a["lat"], a["lon"], inc_lat, inc_lon, borough)
        a["eta_minutes"] = eta
        a["distance_km"] = dist
    ambulances.sort(key=lambda x: x["eta_minutes"])
    return ambulances


def enrich_hospitals_osrm(hospitals, inc_lat, inc_lon, borough):
    """
    Replace Haversine transport times with OSRM road times.
    Hospital lat/lon are fetched from server._hospitals_df because
    get_available_hospitals() does not include coordinates in its output dict.
    """
    for h in hospitals:
        hi = server._hospitals_df[
            server._hospitals_df["hospital_id"] == str(h["hospital_id"])
        ]
        if hi.empty:
            continue
        h_lat = float(hi.iloc[0]["lat"])
        h_lon = float(hi.iloc[0]["lon"])
        eta, dist = osrm_eta(inc_lat, inc_lon, h_lat, h_lon, borough)
        h["transport_minutes"] = eta
        h["distance_km"]       = dist
    hospitals.sort(key=lambda x: x["transport_minutes"])
    return hospitals


# ══════════════════════════════════════════════════════════════════════════════
# LLM HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def get_llm():
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE,
        temperature=0.0,
        num_predict=800,
    )


def extract_json(text):
    if not text:
        return {}
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            return {}
    return {}


async def ask_llm(llm, prompt):
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    raw      = response.content
    parsed   = extract_json(raw)
    return parsed, raw


# ══════════════════════════════════════════════════════════════════════════════
# PROMPT BUILDERS — 4 strategies × 3 agents = 12 prompts
# ══════════════════════════════════════════════════════════════════════════════

# ── TRIAGE PROMPTS ─────────────────────────────────────────────────────────────

def triage_prompt_zero_shot(batch):
    lines = "\n".join([
        f"  id={i['request_id']}  call_type={i['call_type']}  "
        f"severity={i['severity_level']}  als_required={i['als_required']}  "
        f"borough={i['borough']}"
        for i in batch
    ])
    return f"""You are an EMS triage coordinator.

Rank these incidents from most urgent to least urgent.
Use only the IDs listed.
If you are unsure, still return a complete valid ranking with every incident ID.
Do not refuse or say you cannot answer.

INCIDENTS:
{lines}

Return JSON only:
{{"priority_order": ["id1", "id2", ...], "explanation": "brief reasoning"}}"""


def triage_prompt_cot(batch):
    lines = "\n".join([
        f"  id={i['request_id']}  call_type={i['call_type']}  "
        f"severity={i['severity_level']}  als_required={i['als_required']}  "
        f"borough={i['borough']}"
        for i in batch
    ])
    return f"""You are an EMS triage coordinator.

Rank these incidents using ONLY the provided fields. Do not invent clinical or
medical explanations. Do not assume what a severity number or call_type "means"
clinically — treat call_type as a label only and severity_level as an ordering
signal only.

Apply this priority order strictly:
1. als_required=True ranks before als_required=False.
2. Within the same als_required group, a LOWER severity_level number is MORE
   urgent (severity 1 is more urgent than severity 4). This is how the data is
   coded; use it exactly as stated.
3. If still tied, keep the input order.
Do not invent medical reasoning to override these rules.

If you are unsure, still return a complete valid ranking with every incident ID.
Do not refuse or say you cannot answer.

INCIDENTS:
{lines}

Think through the rules above, then return JSON only:
{{"priority_order": ["id1", "id2", ...], "explanation": "which rule decided each placement, no invented medical interpretation"}}"""


def triage_prompt_role_based(batch):
    lines = "\n".join([
        f"  id={i['request_id']}  call_type={i['call_type']}  "
        f"severity={i['severity_level']}  als_required={i['als_required']}  "
        f"borough={i['borough']}"
        for i in batch
    ])
    return f"""You are a senior NYC EMS dispatcher with 15 years of experience.
You have handled thousands of calls and know which situations deteriorate fastest.

Rank these incidents by urgency based on your operational expertise.
If you are unsure, still return a complete valid ranking with every incident ID.
Do not refuse or say you cannot answer.

INCIDENTS:
{lines}

Return JSON only:
{{"priority_order": ["id1", "id2", ...], "explanation": "dispatcher reasoning"}}"""


def triage_prompt_self_refine(batch):
    lines = "\n".join([
        f"  id={i['request_id']}  call_type={i['call_type']}  "
        f"severity={i['severity_level']}  als_required={i['als_required']}  "
        f"borough={i['borough']}"
        for i in batch
    ])
    return f"""You are an EMS triage coordinator.

Step 1: Rank these incidents from most to least urgent.
Step 2: Review your ranking — would any swap improve patient outcomes?
Step 3: Output your final verified ranking.
If you are unsure, still return a complete valid ranking with every incident ID.
Do not refuse or say you cannot answer.

INCIDENTS:
{lines}

Return JSON only (final verified ranking):
{{"priority_order": ["id1", "id2", ...], "explanation": "reasoning including any adjustments"}}"""


# ── AMBULANCE PROMPTS ──────────────────────────────────────────────────────────

def _amb_context(incident, ambulances):
    als_ambs = [a for a in ambulances if a["is_als"]]
    bls_ambs = [a for a in ambulances if not a["is_als"]]

    def fmt(a):
        return (f"  id={a['ambulance_id']}  type={a['ambulance_type']}  "
                f"ETA={a['eta_minutes']}min  dist={a['distance_km']}km  "
                f"borough={a['borough']}  dispatches={a['dispatch_count']}")

    als_sec = "\n".join(fmt(a) for a in als_ambs) or "  (none)"
    bls_sec = "\n".join(fmt(a) for a in bls_ambs) or "  (none)"
    valid   = [str(a["ambulance_id"]) for a in ambulances]
    return als_sec, bls_sec, valid


def amb_prompt_zero_shot(incident, ambulances):
    als_sec, bls_sec, valid = _amb_context(incident, ambulances)
    return f"""You are an EMS logistics agent.

Choose the best ambulance for this incident.
If you are unsure, still return one valid ambulance ID from the list.
Do not refuse or say you cannot answer.

INCIDENT:
  id={incident['request_id']}  call_type={incident['call_type']}
  severity={incident['severity_level']}  borough={incident['borough']}
  als_required={incident['als_required']}

ALS AMBULANCES:
{als_sec}

BLS AMBULANCES:
{bls_sec}

Valid IDs: {valid}
Return JSON only:
{{"chosen_ambulance_id": "ID", "explanation": "brief reasoning"}}"""


def amb_prompt_cot(incident, ambulances):
    als_sec, bls_sec, valid = _amb_context(incident, ambulances)
    return f"""You are an EMS logistics agent.

Choose ONE ambulance using ONLY these rules and the provided fields. Do not
invent clinical interpretations of call_type or severity.

Rules:
1. If als_required=True, prefer an ALS unit.
2. If als_required=True but NO ALS candidate exists, choose the best BLS unit
   as a fallback and set decision_type="BLS_FALLBACK_FOR_ALS".
3. If als_required=False, choose the closest suitable ambulance.
4. Prefer lower ETA.
5. Use expected busy_until only if provided; do not fabricate it.
6. Return JSON only.

INCIDENT:
  id={incident['request_id']}  call_type={incident['call_type']}
  severity={incident['severity_level']}  borough={incident['borough']}
  als_required={incident['als_required']}

ALS AMBULANCES:
{als_sec}

BLS AMBULANCES:
{bls_sec}

Valid IDs: {valid}
Return JSON only:
{{"chosen_ambulance_id": "...", "decision_type": "ALS_MATCH | BLS_NORMAL | BLS_FALLBACK_FOR_ALS", "reason": "short factual reason, no invented medical interpretation"}}"""


def amb_prompt_role_based(incident, ambulances):
    als_sec, bls_sec, valid = _amb_context(incident, ambulances)
    return f"""You are a senior NYC EMS dispatcher with 15 years of experience.

Select the best available unit for this call based on your operational knowledge.
If you are unsure, still return one valid ambulance ID from the list.
Do not refuse or say you cannot answer.

INCIDENT:
  id={incident['request_id']}  call_type={incident['call_type']}
  severity={incident['severity_level']}  borough={incident['borough']}
  als_required={incident['als_required']}

ALS AMBULANCES:
{als_sec}

BLS AMBULANCES:
{bls_sec}

Valid IDs: {valid}
Return JSON only:
{{"chosen_ambulance_id": "ID", "explanation": "dispatcher reasoning"}}"""


def amb_prompt_self_refine(incident, ambulances):
    als_sec, bls_sec, valid = _amb_context(incident, ambulances)
    return f"""You are an EMS logistics agent.

Step 1: Choose the best ambulance for this incident.
Step 2: Verify — is there a better option you overlooked?
Step 3: Output your final verified choice.

INCIDENT:
  id={incident['request_id']}  call_type={incident['call_type']}
  severity={incident['severity_level']}  borough={incident['borough']}
  als_required={incident['als_required']}

ALS AMBULANCES:
{als_sec}

BLS AMBULANCES:
{bls_sec}

Valid IDs: {valid}
Return JSON only (final verified choice):
{{"chosen_ambulance_id": "ID", "explanation": "reasoning including any revision"}}"""


# ── HOSPITAL PROMPTS ───────────────────────────────────────────────────────────

def _hosp_context(incident, hospitals):
    def fmt(h):
        return (f"  id={h['hospital_id']}  name={h['name'][:30]}  "
                f"transport={h['transport_minutes']}min  dist={h['distance_km']}km  "
                f"occ={h['occ_ratio']:.0%}  borough={h['borough']}")
    lines = "\n".join(fmt(h) for h in hospitals)
    valid = [str(h["hospital_id"]) for h in hospitals]
    return lines, valid


def hosp_prompt_zero_shot(incident, hospitals):
    lines, valid = _hosp_context(incident, hospitals)
    return f"""You are an EMS hospital selection agent.

Choose the best hospital for this incident.
If you are unsure, still return one valid hospital ID from the list.
Do not refuse or say you cannot answer.

INCIDENT:
  id={incident['request_id']}  call_type={incident['call_type']}
  severity={incident['severity_level']}  borough={incident['borough']}

HOSPITALS:
{lines}

Valid IDs: {valid}
Return JSON only:
{{"chosen_hospital_id": "ID", "explanation": "brief reasoning"}}"""


def hosp_prompt_cot(incident, hospitals):
    lines, valid = _hosp_context(incident, hospitals)
    return f"""You are an EMS hospital selection agent.

Choose ONE hospital using ONLY these rules and the provided fields (occupancy
and transport time). Do not invent clinical interpretations.

Rules:
1. Avoid saturated hospitals if possible.
2. Prefer lower occupancy.
3. Prefer shorter transport time.
4. Explain the trade-off factually.
5. Return JSON only.

INCIDENT:
  id={incident['request_id']}  call_type={incident['call_type']}
  severity={incident['severity_level']}  borough={incident['borough']}

HOSPITALS:
{lines}

Valid IDs: {valid}
Return JSON only:
{{"chosen_hospital_id": "...", "decision_type": "LOW_OCCUPANCY | FASTEST_TRANSPORT | BALANCED", "reason": "short factual reason"}}"""


def hosp_prompt_role_based(incident, hospitals):
    lines, valid = _hosp_context(incident, hospitals)
    return f"""You are a senior NYC EMS dispatcher with 15 years of experience.

Select the best hospital for this patient based on your operational expertise.
If you are unsure, still return one valid hospital ID from the list.
Do not refuse or say you cannot answer.

INCIDENT:
  id={incident['request_id']}  call_type={incident['call_type']}
  severity={incident['severity_level']}  borough={incident['borough']}

HOSPITALS:
{lines}

Valid IDs: {valid}
Return JSON only:
{{"chosen_hospital_id": "ID", "explanation": "dispatcher reasoning"}}"""


def hosp_prompt_self_refine(incident, hospitals):
    lines, valid = _hosp_context(incident, hospitals)
    return f"""You are an EMS hospital selection agent.

Step 1: Select the best hospital for this patient.
Step 2: Verify — is there a better hospital given capacity and transport time?
Step 3: Output your final verified selection.
If you are unsure, still return one valid hospital ID from the list.
Do not refuse or say you cannot answer.

INCIDENT:
  id={incident['request_id']}  call_type={incident['call_type']}
  severity={incident['severity_level']}  borough={incident['borough']}

HOSPITALS:
{lines}

Valid IDs: {valid}
Return JSON only (final verified selection):
{{"chosen_hospital_id": "ID", "explanation": "reasoning including any revision"}}"""


# ── PROMPT DISPATCH TABLE ──────────────────────────────────────────────────────

TRIAGE_PROMPTS = {"cot": triage_prompt_cot}
AMB_PROMPTS = {"cot": amb_prompt_cot}
HOSP_PROMPTS = {"cot": hosp_prompt_cot}


# ══════════════════════════════════════════════════════════════════════════════
# AGENTS
# ══════════════════════════════════════════════════════════════════════════════

async def triage_agent(batch, llm, strategy):
    if len(batch) == 1:
        inc = batch[0]
        return {
            "priority_order": [str(inc["request_id"])],
            "explanation":    f"Single incident: {inc['call_type']} sev={inc['severity_level']}."
        }

    all_ids     = [str(i["request_id"]) for i in batch]
    prompt      = TRIAGE_PROMPTS[strategy](batch)
    parsed, raw = await ask_llm(llm, prompt)

    order = [str(x) for x in parsed.get("priority_order", []) if str(x) in all_ids]
    for rid in all_ids:
        if rid not in order:
            order.append(rid)

    return {
        "priority_order": order,
        "explanation":    _safe_text(parsed.get("explanation", parsed.get("reason")), raw)
    }


def _safe_text(value, fallback, max_len=500):
    """
    Ensure 'explanation' is always a plain string before it's stored or
    sliced. Small/local LLMs sometimes return a nested object (dict/list)
    for a field the prompt asked to be a plain string -- str(value)
    guarantees [:N] slicing never crashes downstream.
    """
    if isinstance(value, str) and value.strip():
        return value[:max_len]
    if value:
        return str(value)[:max_len]
    return str(fallback)[:max_len]


async def logistics_agent(incident, ambulances, llm, strategy):
    if not ambulances:
        return {"chosen_ambulance_id": "", "explanation": "No ambulances available.",
                "fallback_used": False, "llm_invalid_json": False}

    valid_ids   = [str(a["ambulance_id"]) for a in ambulances]
    prompt      = AMB_PROMPTS[strategy](incident, ambulances)
    parsed, raw = await ask_llm(llm, prompt)

    fallback_used    = False
    llm_invalid_json = False
    chosen_id        = str(parsed.get("chosen_ambulance_id", "")).strip()

    if chosen_id not in valid_ids:
        llm_invalid_json = True
        fallback_used    = True
        if incident["als_required"]:
            als = [a for a in ambulances if a["is_als"]]
            chosen_id = als[0]["ambulance_id"] if als else ambulances[0]["ambulance_id"]
        else:
            chosen_id = ambulances[0]["ambulance_id"]

    return {
        "chosen_ambulance_id": chosen_id,
        "decision_type":       str(parsed.get("decision_type", "")),
        "explanation":         _safe_text(parsed.get("reason", parsed.get("explanation")), raw),
        "fallback_used":       fallback_used,
        "llm_invalid_json":    llm_invalid_json,
    }


async def hospital_agent(incident, hospitals, llm, strategy):
    if not hospitals:
        return {"chosen_hospital_id": "", "explanation": "No hospitals available.",
                "fallback_used": False, "llm_invalid_json": False}

    valid_ids   = [str(h["hospital_id"]) for h in hospitals]
    prompt      = HOSP_PROMPTS[strategy](incident, hospitals)
    parsed, raw = await ask_llm(llm, prompt)

    fallback_used    = False
    llm_invalid_json = False
    chosen_id        = str(parsed.get("chosen_hospital_id", "")).strip()

    if chosen_id not in valid_ids:
        llm_invalid_json = True
        fallback_used    = True
        ok = [h for h in hospitals if not h["is_saturated"]]
        chosen_id = ok[0]["hospital_id"] if ok else hospitals[0]["hospital_id"]

    return {
        "chosen_hospital_id": chosen_id,
        "decision_type":      str(parsed.get("decision_type", "")),
        "explanation":        _safe_text(parsed.get("reason", parsed.get("explanation")), raw),
        "fallback_used":      fallback_used,
        "llm_invalid_json":   llm_invalid_json,
    }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════


SCENE_TIME_MIN   = 25.0
OFFLOAD_TIME_MIN = 12.0
FALLBACK_REASON  = ("ALS required but no ALS unit available; "
                    "BLS dispatched as operational fallback.")


def _debug_row(incident, batch_number, status, **kw):
    stats = server.get_incident_queue_stats(str(incident["request_id"]))
    server.log_incident_debug({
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
    })


async def main():
    if len(sys.argv) < 3:
        print("Usage: python llm_agent.py cot <dataset.csv>")
        sys.exit(1)

    strategy     = sys.argv[1].lower().strip()
    dataset_path = sys.argv[2].strip()

    if strategy not in VALID_STRATEGIES:
        print(f"Unknown strategy: {strategy}. Only 'cot' is supported.")
        sys.exit(1)

    mode = f"llm_{strategy}"

    _dir          = os.path.dirname(os.path.abspath(__file__))
    _abs_path     = os.path.join(_dir, dataset_path) if not os.path.isabs(dataset_path) else dataset_path
    _scenario_dir = os.path.dirname(_abs_path)
    _name         = os.path.basename(dataset_path).replace(".csv", "")

    server.SCENARIO_NAME = _name
    server.STRATEGY_NAME = strategy
    server.REQUESTS_CSV  = _abs_path
    server.RESULTS_CSV   = os.path.join(_scenario_dir, f"results_{_name}_{strategy}.csv")
    server.DECISIONS_CSV = os.path.join(_scenario_dir, f"decisions_{_name}_{strategy}.csv")

    amb_path, hosp_path = _resolve_scenario_files(_abs_path, _scenario_dir)
    server.AMBULANCES_CSV = amb_path
    server.HOSPITALS_CSV  = hosp_path
    traffic_scenarios = ("S6_traffic_disruption", "S7_cascading_failure")
    server.TRAFFIC_MULTIPLIER = 1.4 if _name in traffic_scenarios else 1.0
    global TRAFFIC_MULTIPLIER
    TRAFFIC_MULTIPLIER = 1.4 if _name in traffic_scenarios else 1.0

    server.init(clear_outputs=True)
    llm = get_llm()

    print(SEP)
    print(f"  EMS LLM SIMULATION (queueing edition)")
    print(f"  Strategy     : {strategy.upper()}")
    print(f"  Ambulances   : {os.path.basename(amb_path)}")
    print(f"  Hospitals    : {os.path.basename(hosp_path)}")
    print(f"  Dataset      : {dataset_path}")
    print(f"  Results      : results_{_name}_{strategy}.csv")
    print(f"  Model        : {OLLAMA_MODEL}")
    print(SEP)

    processed = failed = als_mismatch = requeued_total = batch_number = 0
    last_batch_time = None

    while True:
        batch = server.get_next_batch()
        if not batch:
            break

        batch_number += 1
        current_time  = batch[0]["minute_bucket"]
        last_batch_time = current_time
        print(f"\n{'-'*80}")
        print(f"  [TIME] {current_time}  |  BATCH {batch_number}  |  incidents={len(batch)}")
        print(f"{'-'*80}")

        # ── AGENT 1: TRIAGE ────────────────────────────────────────────────────
        triage = await triage_agent(batch, llm, strategy)
        print(f"  [TRIAGE] {triage['priority_order']}")

        ordered_batch = sorted(batch,
            key=lambda x: triage["priority_order"].index(str(x["request_id"]))
            if str(x["request_id"]) in triage["priority_order"] else 999)

        for incident in ordered_batch:
            request_id = str(incident["request_id"])
            tag = "(waiter)" if incident.get("is_waiter") else ""
            print(f"\n  → INC {request_id} {tag} | {incident['call_type']} | "
                  f"sev={incident['severity_level']} | "
                  f"{incident['borough']} | ALS={incident['als_required']}")

            # ── AGENT 2: AMBULANCE ──────────────────────────────────────────────
            ambulances = server.get_available_ambulances(
                inc_lat=incident["lat"], inc_lon=incident["lon"],
                borough=incident["borough"],
                als_required=incident["als_required"], limit=12)

            if ambulances:
                ambulances = enrich_ambulances_osrm(
                    ambulances, incident["lat"], incident["lon"], incident["borough"])

            n_ambs = len(ambulances)
            n_als  = sum(1 for a in ambulances if a["is_als"])
            n_bls  = n_ambs - n_als
            print(f"    [AMB_CANDIDATES] ALS={n_als} BLS={n_bls} total={n_ambs}")
            base_ctx = {
                "candidate_als_available":  n_als > 0,
                "candidate_bls_available":  n_bls > 0,
                "num_available_ambulances": n_ambs,
                "num_available_als":        n_als,
                "num_available_bls":        n_bls,
            }

            # ── No unit -> REQUEUE (not fail) ───────────────────────────────────
            if not ambulances:
                server.requeue_incident(request_id, current_time, "no ambulance available")
                requeued_total += 1
                _debug_row(incident, batch_number, "PENDING_REQUEUED",
                           n_als=n_als, n_bls=n_bls, n_ambs=n_ambs,
                           summary="No ambulance available; requeued for next batch.")
                continue

            logistics     = await logistics_agent(incident, ambulances, llm, strategy)
            chosen_amb_id = logistics["chosen_ambulance_id"]
            amb = next((a for a in ambulances if str(a["ambulance_id"]) == str(chosen_amb_id)), None)

            if amb is None:
                # invalid id from LLM even after fallback -> requeue rather than fail
                server.requeue_incident(request_id, current_time, "invalid ambulance id")
                requeued_total += 1
                _debug_row(incident, batch_number, "PENDING_REQUEUED",
                           n_als=n_als, n_bls=n_bls, n_ambs=n_ambs,
                           summary="LLM returned invalid ambulance id; requeued.")
                continue

            is_fallback = bool(incident["als_required"] and amb["ambulance_type"].upper() != "ALS")

            dispatch_resp = server.dispatch_ambulance(chosen_amb_id, request_id)
            if not dispatch_resp.get("success"):
                print(f"    [AMB] ✗ {dispatch_resp.get('error')}")
                server.requeue_incident(request_id, current_time, "dispatch race; unit taken")
                requeued_total += 1
                _debug_row(incident, batch_number, "PENDING_REQUEUED",
                           n_als=n_als, n_bls=n_bls, n_ambs=n_ambs,
                           summary=f"Dispatch failed ({dispatch_resp.get('error')}); requeued.")
                continue

            server.clear_waiting_flag(request_id)
            als_match = (not incident["als_required"]) or (amb["ambulance_type"].upper() == "ALS")
            if not als_match:
                als_mismatch += 1

            chosen_rank = next((i for i, a in enumerate(ambulances)
                                if a["ambulance_id"] == amb["ambulance_id"]), "")
            server.log_ambulance_event(
                event_time=str(current_time), event_type="DISPATCH",
                request_id=request_id, ambulance_id=amb["ambulance_id"],
                ambulance_type=amb["ambulance_type"],
                prev_status="AVAILABLE", new_status="BUSY",
                dispatch_time=str(current_time), eta=amb["eta_minutes"],
                scene=SCENE_TIME_MIN, transport="", offload=OFFLOAD_TIME_MIN,
                mission="", busy_until="",
                als_c=n_als, bls_c=n_bls, total_c=n_ambs, rank=chosen_rank,
                reason=logistics.get("decision_type", "") or "cot_ambulance")
            if is_fallback:
                print(f"    [FALLBACK] ALS required but BLS used ({amb['ambulance_id']})")
                server.log_ambulance_event(
                    event_time=str(current_time), event_type="BLS_FALLBACK_FOR_ALS",
                    request_id=request_id, ambulance_id=amb["ambulance_id"],
                    ambulance_type=amb["ambulance_type"],
                    prev_status="AVAILABLE", new_status="BUSY",
                    dispatch_time=str(current_time), eta=amb["eta_minutes"],
                    scene=SCENE_TIME_MIN, transport="", offload=OFFLOAD_TIME_MIN,
                    mission="", busy_until="",
                    als_c=n_als, bls_c=n_bls, total_c=n_ambs, rank=chosen_rank,
                    reason=FALLBACK_REASON)
            print(f"    [DISPATCH] {chosen_amb_id} ({amb['ambulance_type']}) "
                  f"dispatch_time={current_time}  ETA={amb['eta_minutes']}min  ALS_match={als_match}")

            # ── AGENT 3: HOSPITAL ───────────────────────────────────────────────
            hospitals = server.get_available_hospitals(
                inc_lat=incident["lat"], inc_lon=incident["lon"],
                borough=incident["borough"], limit=12)

            if hospitals:
                hospitals = enrich_hospitals_osrm(
                    hospitals, incident["lat"], incident["lon"], incident["borough"])

            n_hosps = len(hospitals)

            if not hospitals:
                print("    [FAIL] No hospital available")
                server.log_hospital_event(
                    event_time=str(current_time), event_type="NO_HOSPITAL",
                    request_id=request_id, hospital_id="", hospital_name="",
                    prev_occ="", new_occ="", capacity="", load="",
                    transport_min="", distance_km="", is_saturated="",
                    reason="no accepting hospital")
                server.fail_request(request_id, "NO_HOSPITAL")
                server.save_failed_result(request_id, batch_number, "NO_HOSPITAL",
                    incident, {**base_ctx, "num_available_hospitals": 0}, mode=mode)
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

            hospital_decision = await hospital_agent(incident, hospitals, llm, strategy)
            chosen_hosp_id    = hospital_decision["chosen_hospital_id"]
            hosp = next((h for h in hospitals if str(h["hospital_id"]) == str(chosen_hosp_id)), None)

            if hosp is None:
                print("    [FAIL] Invalid hospital ID")
                server.fail_request(request_id, "INVALID_HOSPITAL")
                server.save_failed_result(request_id, batch_number, "INVALID_HOSPITAL",
                    incident, {**base_ctx, "num_available_hospitals": n_hosps}, mode=mode)
                _debug_row(incident, batch_number, "FAILED_INVALID_HOSPITAL",
                           amb_id=amb["ambulance_id"], amb_type=amb["ambulance_type"],
                           eta=amb["eta_minutes"], als_match=als_match,
                           fallback_used=is_fallback, n_als=n_als, n_bls=n_bls,
                           n_ambs=n_ambs, n_hosps=n_hosps,
                           failure_reason="INVALID_HOSPITAL",
                           summary="LLM returned invalid hospital id.")
                failed += 1
                continue

            assign = server.assign_hospital(
                chosen_hosp_id, request_id, current_time=current_time,
                transport_min=hosp["transport_minutes"], distance_km=hosp["distance_km"])
            occ_before = assign.get("occ_before", hosp["occ_ratio"])
            occ_after  = assign.get("occ_after", hosp["occ_ratio"])
            print(f"    [HOSPITAL] {chosen_hosp_id} ({hosp['name'][:25]}) "
                  f"occ {occ_before:.0%}→{occ_after:.0%}  transport={hosp['transport_minutes']}min")

            # Use the batch/dispatch time (`current_time`) so busy_until is
            # computed from the actual dispatch moment rather than the incident time.
            complete = server.complete_request(
                request_id=request_id, ambulance_id=chosen_amb_id,
                current_time=current_time,
                eta_to_scene_min=amb["eta_minutes"],
                scene_min=SCENE_TIME_MIN,
                transport_min=hosp["transport_minutes"],
                offload_min=OFFLOAD_TIME_MIN,
                total_distance_km=amb["distance_km"] + hosp["distance_km"])

            wait_min = server.set_wait_minutes(request_id, current_time)
            stats = server.get_incident_queue_stats(request_id)

            server.log_ambulance_event(
                event_time=str(current_time), event_type="DISPATCH_COMPLETE",
                request_id=request_id, ambulance_id=amb["ambulance_id"],
                ambulance_type=amb["ambulance_type"],
                prev_status="BUSY", new_status="BUSY",
                dispatch_time=str(complete.get("dispatch_time", "")),
                eta=amb["eta_minutes"], scene=SCENE_TIME_MIN,
                transport=hosp["transport_minutes"], offload=OFFLOAD_TIME_MIN,
                mission=complete.get("mission_minutes", ""),
                busy_until=complete.get("busy_until", ""),
                als_c=n_als, bls_c=n_bls, total_c=n_ambs, rank=chosen_rank,
                reason="mission scheduled; busy_until set")

            fallback_used    = is_fallback or logistics["fallback_used"] or hospital_decision["fallback_used"]
            llm_invalid_json = logistics["llm_invalid_json"] or hospital_decision["llm_invalid_json"]

            server.save_result({
                "request_id":               request_id,
                "batch_number":             batch_number,
                "mode":                     mode,
                "status":                   "DONE",
                "incident_datetime":        incident["incident_datetime"],
                "minute_bucket":            incident.get("orig_minute_bucket", incident["minute_bucket"]),
                "call_type":                incident["call_type"],
                "severity_level":           incident["severity_level"],
                "borough":                  incident["borough"],
                "als_required":             incident["als_required"],
                "ambulance_id":             chosen_amb_id,
                "ambulance_type":           amb["ambulance_type"],
                "ambulance_borough":        amb["borough"],
                "eta_minutes":              amb["eta_minutes"],
                "distance_to_scene_km":     amb["distance_km"],
                "als_bls_match":            als_match,
                "hospital_id":              chosen_hosp_id,
                "hospital_name":            hosp["name"],
                "hospital_borough":         hosp["borough"],
                "hospital_occ_ratio":       occ_after,
                "t_transport_min":          hosp["transport_minutes"],
                "hospital_distance_km":     hosp["distance_km"],
                "t_scene_min":              SCENE_TIME_MIN,
                "t_offload_min":            OFFLOAD_TIME_MIN,
                "t_mission_min":            complete.get("mission_minutes", ""),
                "busy_until":               complete.get("busy_until", ""),
                "fallback_used":            fallback_used,
                "llm_invalid_json":         llm_invalid_json,
                "candidate_als_available":  n_als > 0,
                "candidate_bls_available":  n_bls > 0,
                "num_available_ambulances": n_ambs,
                "num_available_als":        n_als,
                "num_available_bls":        n_bls,
                "num_available_hospitals":  n_hosps,
                "triage_reasoning":         triage["explanation"][:500],
                "logistics_reasoning":      (FALLBACK_REASON if is_fallback
                                             else logistics["explanation"][:500]),
                "hospital_reasoning":       hospital_decision["explanation"][:500],
                "failure_reason":           "",
                "times_requeued":           stats["times_requeued"],
                "wait_minutes":             stats["wait_minutes"],
                "saved_at":                 datetime.now().isoformat(),
            })

            _debug_row(incident, batch_number, "DONE",
                       amb_id=chosen_amb_id, amb_type=amb["ambulance_type"],
                       eta=amb["eta_minutes"], busy_until=complete.get("busy_until", ""),
                       als_match=als_match, fallback_used=fallback_used,
                       fallback_reason=FALLBACK_REASON if is_fallback else "",
                       hosp_id=chosen_hosp_id, hosp_name=hosp["name"],
                       occ_before=occ_before, occ_after=occ_after,
                       transport=hosp["transport_minutes"],
                       mission=complete.get("mission_minutes", ""),
                       n_als=n_als, n_bls=n_bls, n_ambs=n_ambs, n_hosps=n_hosps,
                       summary=(f"Dispatched {amb['ambulance_type']} "
                                f"{'(BLS fallback) ' if is_fallback else ''}"
                                f"ETA={amb['eta_minutes']}min; hospital {chosen_hosp_id} "
                                f"occ→{occ_after:.0%}; waited {wait_min:.1f}min."))
            processed += 1
            print(f"    [SAVE] ✓  wait={wait_min:.1f}min  requeued={stats['times_requeued']}")

        print(f"\n  [SNAP] {server.get_system_snapshot()}")

    # ── Terminal failure pass ──────────────────────────────────────────────────
    server.finalize_wait_for_unserved(last_batch_time or datetime.now())
    for rid in server.get_all_pending():
        server.fail_request(rid, "NO_AMBULANCE")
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
    print(f"  FINISHED — {strategy.upper()}")
    print(f"  Processed        : {processed}")
    print(f"  Failed (terminal): {failed}")
    print(f"  Requeue events   : {requeued_total}")
    print(f"  ALS mismatches   : {als_mismatch}")
    print(f"  Results          : {server.RESULTS_CSV}")
    print(SEP)


if __name__ == "__main__":
    asyncio.run(main())