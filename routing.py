"""
routing.py — Road-network routing via self-hosted OSRM, with Haversine fallback.

Used by server.py to compute:
  - ambulance-to-incident ETA  (get_available_ambulances)
  - incident-to-hospital ETA   (get_available_hospitals)

OSRM must be running locally:
  docker run -t -i -p 5000:5000 -v "${PWD}:/data" osrm/osrm-backend \
    osrm-routed --algorithm mld /data/new-york-260417.osrm

If OSRM is unreachable, falls back to Haversine + borough speed.
The `source` field in every return tells you which was used —
this is logged in RESULTS_CSV so you can report OSRM coverage rate.
"""

import math
import requests

# ── OSRM server location (change only if you run OSRM on a different port)
OSRM_BASE_URL  = "http://localhost:5000"
OSRM_TIMEOUT   = 2.0          # seconds — keeps simulation fast

# ── Fixed dispatch delay added to every ETA (crew notification + wheels rolling)
DISPATCH_DELAY_MIN = 1.5

# ── Borough average speeds used ONLY when OSRM is unreachable
BOROUGH_SPEED = {
    "MANHATTAN":              20.0,
    "BROOKLYN":               28.0,
    "BRONX":                  30.0,
    "QUEENS":                 32.0,
    "STATEN ISLAND":          38.0,
    "RICHMOND / STATEN ISLAND": 38.0,
}
DEFAULT_SPEED = 28.0


# ── Low-level helpers ──────────────────────────────────────────────────────────

def _haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line distance between two GPS points, in kilometres."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(float, [lat1, lon1, lat2, lon2])
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1))
         * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _haversine_fallback(lat1, lon1, lat2, lon2, borough=""):
    """Return (eta_min, dist_km, 'haversine_fallback')."""
    borough = str(borough).upper().strip()
    speed   = BOROUGH_SPEED.get(borough, DEFAULT_SPEED)
    d_km    = _haversine_km(lat1, lon1, lat2, lon2)
    eta     = (d_km / max(speed, 1.0)) * 60.0 + DISPATCH_DELAY_MIN
    return round(eta, 2), round(d_km, 3), "haversine_fallback"


# ── Public API ─────────────────────────────────────────────────────────────────

def get_route(lat1, lon1, lat2, lon2, borough=""):
    """
    Return (eta_minutes, distance_km, source).

    source is 'osrm' or 'haversine_fallback'.
    Never raises — always returns usable numbers.

    Parameters
    ----------
    lat1, lon1 : float   origin  (ambulance station or incident)
    lat2, lon2 : float   destination
    borough    : str     used only for fallback speed lookup
    """
    url = (
        f"{OSRM_BASE_URL}/route/v1/driving/"
        f"{float(lon1)},{float(lat1)};{float(lon2)},{float(lat2)}"
        f"?overview=false"
    )
    try:
        resp = requests.get(url, timeout=OSRM_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()

        if data.get("code") != "Ok" or not data.get("routes"):
            return _haversine_fallback(lat1, lon1, lat2, lon2, borough)

        route      = data["routes"][0]
        eta_min    = (route["duration"] / 60.0) + DISPATCH_DELAY_MIN
        dist_km    = route["distance"] / 1000.0
        return round(eta_min, 2), round(dist_km, 3), "osrm"

    except Exception:
        return _haversine_fallback(lat1, lon1, lat2, lon2, borough)


def osrm_available():
    """Return True if the OSRM server responds correctly. Used at startup."""
    try:
        resp = requests.get(
            f"{OSRM_BASE_URL}/route/v1/driving/"
            "-73.9857,40.7484;-73.9776,40.7614?overview=false",
            timeout=OSRM_TIMEOUT,
        )
        return resp.status_code == 200 and resp.json().get("code") == "Ok"
    except Exception:
        return False


# ── Quick test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ok = osrm_available()
    print(f"OSRM reachable : {ok}")
    eta, dist, src = get_route(40.7580, -73.9855, 40.7829, -73.9654, "MANHATTAN")
    print(f"Times Square -> Central Park : ETA={eta} min  dist={dist} km  source={src}")