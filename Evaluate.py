"""
evaluate.py — EMS metrics, figures, and text summary (greedy / random / cot)
============================================================================
Scans scenarios/ for results_<scenario>_<strategy>.csv, computes one metrics
row per (scenario, strategy), and writes:

  metrics_baselines.csv    greedy + random, all scenarios (rule-based baselines)
  metrics_cot.csv          cot only, all scenarios (LLM strategy)
  metrics_table.csv        the full combined table (all strategies)
  summary_report.txt       a plain-language text report with both tables
  figures/                 per-scenario, degradation, and combined figures

Every metric carries an explicit UNIT (see METRIC_UNITS below).
Run:  python evaluate.py
"""

import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE     = os.path.dirname(os.path.abspath(__file__))
SCEN_DIR = os.path.join(BASE, "scenarios")
OUT_DIR  = os.path.join(BASE, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Labels / ordering ──────────────────────────────────────────────────────────
SCENARIO_ORDER  = ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]
SCENARIO_LABELS = {
    "S1": "S1 Normal", "S2": "S2 ALS Scarcity", "S3": "S3 Hospital Congestion",
    "S4": "S4 Demand Surge", "S5": "S5 High-Acuity Stress",
    "S6": "S6 Traffic Disruption", "S7": "S7 Cascading Failure",
}
STRATEGY_ORDER   = ["greedy", "random", "cot"]
BASELINE_ORDER   = ["greedy", "random"]
STRATEGY_LABELS  = {"greedy": "Greedy", "random": "Random", "cot": "CoT"}
COLORS           = {"greedy": "#2196F3", "random": "#9E9E9E", "cot": "#4CAF50"}

# Saturation threshold (occupancy at/above which a hospital is "saturated")
SATURATION_THRESHOLD = 0.90

# ── Metric UNITS (shown in every output) ────────────────────────────────────────
# key -> (human label, unit string)
METRIC_UNITS = {
    "Total":          ("Total incidents",        "count"),
    "Processed":      ("Processed",              "count"),
    "Failed":         ("Failed",                 "count"),
    "SuccessRate":    ("Success rate",           "%"),
    "FailRate":       ("Failure rate",           "%"),
    "ALSCompliance":  ("ALS compliance",         "%"),
    "ALSViolation":   ("ALS violation",          "%"),
    "MeanETA":        ("Mean ETA",               "min"),
    "ETA_CI":         ("Mean ETA 95% CI half-width", "min"),
    "P90_ETA_ALS":    ("P90 ETA (ALS calls)",    "min"),
    "P90_ETA_BLS":    ("P90 ETA (BLS calls)",    "min"),
    "MeanMission":    ("Mean mission time",      "min"),
    "MeanWait":       ("Mean wait",              "min"),
    "MaxWait":        ("Max wait",               "min"),
    "MeanRequeued":   ("Mean requeues",          "batches"),
    "AmbulanceGini":  ("Ambulance workload Gini","0-1 index"),
    "HospitalGini":   ("Hospital load Gini",     "0-1 index"),
    "HospSaturation": ("Hospital saturation",    "%"),
    "ValidJSONRate":  ("Valid JSON rate",        "%"),
    "FallbackRate":   ("Fallback rate",          "%"),
    "BLSFallbacks":   ("BLS-for-ALS fallbacks",  "count"),
}

# columns in display order for the CSV tables
METRIC_COLS = [
    "Total", "Processed", "Failed", "SuccessRate", "FailRate",
    "ALSCompliance", "ALSViolation",
    "MeanETA", "ETA_CI", "P90_ETA_ALS", "P90_ETA_BLS",
    "MeanMission", "MeanWait", "MaxWait", "MeanRequeued",
    "AmbulanceGini", "HospitalGini", "HospSaturation",
    "ValidJSONRate", "FallbackRate", "BLSFallbacks",
]

RESULT_PATTERN = re.compile(r"^results_(S[1-7])_.+_(greedy|random|cot)\.csv$")


# ── Discovery ──────────────────────────────────────────────────────────────────
def discover_result_files():
    found = {}
    for fpath in glob.glob(os.path.join(SCEN_DIR, "results_*.csv")):
        m = RESULT_PATTERN.match(os.path.basename(fpath))
        if m:
            found[(m.group(1), m.group(2))] = fpath
    return found


# ── Metric helpers ──────────────────────────────────────────────────────────────
def _mean(series):
    return round(series.mean(), 2) if len(series) else None


def _p90(series):
    """90th percentile, in minutes."""
    return round(float(np.percentile(series, 90)), 2) if len(series) else None


def _ci_halfwidth(series):
    """Half-width of the 95% confidence interval of the mean: 1.96*std/sqrt(n)."""
    n = len(series)
    if n < 2:
        return None
    return round(1.96 * float(series.std(ddof=1)) / np.sqrt(n), 2)


def _gini(counts):
    """
    Gini coefficient of a list of per-unit counts (e.g. missions per ambulance).
    0.0 = perfectly equal workload, ->1.0 = extreme concentration on few units.
    Uses the mean-absolute-difference formulation:
        G = sum_i sum_j |x_i - x_j| / (2 * n^2 * mean)
    """
    x = np.asarray([c for c in counts], dtype=float)
    if x.size == 0 or x.sum() == 0:
        return None
    n  = x.size
    mu = x.mean()
    mad = np.abs(x.reshape(-1, 1) - x.reshape(1, -1)).sum()
    return round(mad / (2 * n * n * mu), 3)


def compute_metrics(found, fleet_sizes=None):
    """One metrics row per (scenario, strategy)."""
    rows = []
    for (scen, strat), fpath in found.items():
        df    = pd.read_csv(fpath)
        total = len(df)
        done  = df[df["status"] == "DONE"].copy()
        n_done, n_failed = len(done), total - len(done)

        row = {k: None for k in METRIC_COLS}
        row.update({"Scenario": scen, "Strategy": strat,
                    "Total": total, "Processed": n_done, "Failed": n_failed})
        row["SuccessRate"] = round(n_done / total * 100, 1) if total else 0.0
        row["FailRate"]    = round(n_failed / total * 100, 1) if total else 0.0

        if n_done > 0:
            # ── Operational efficiency (minutes) ───────────────────────────────
            row["MeanMission"] = _mean(done["t_mission_min"])
            row["MeanETA"]     = _mean(done["eta_minutes"])
            row["ETA_CI"]      = _ci_halfwidth(done["eta_minutes"])

            als_calls = done[done["als_required"] == True]
            bls_calls = done[done["als_required"] == False]
            if len(als_calls) > 0:
                row["P90_ETA_ALS"] = _p90(als_calls["eta_minutes"])
            if len(bls_calls) > 0:
                row["P90_ETA_BLS"] = _p90(bls_calls["eta_minutes"])

            # ── Clinical safety (%) ────────────────────────────────────────────
            if len(als_calls) > 0:
                comp = round(als_calls["als_bls_match"].mean() * 100, 1)
                row["ALSCompliance"] = comp
                row["ALSViolation"]  = round(100 - comp, 1)

            # ── Wait / requeue (min / batches) ─────────────────────────────────
            if "wait_minutes" in done.columns:
                row["MeanWait"] = _mean(done["wait_minutes"])
                row["MaxWait"]  = round(done["wait_minutes"].max(), 2)
            if "times_requeued" in done.columns:
                row["MeanRequeued"] = _mean(done["times_requeued"])

            # ── Resource fairness ──────────────────────────────────────────────
            # Ambulance Gini over ALL ambulances in the fleet (idle units count
            # as 0 missions) if a fleet size is known; else over used units only.
            used_amb = done["ambulance_id"].value_counts()
            if fleet_sizes and (scen, strat) in fleet_sizes and fleet_sizes[(scen, strat)]:
                fleet_n = fleet_sizes[(scen, strat)]
                counts = list(used_amb.values) + [0] * max(fleet_n - len(used_amb), 0)
            else:
                counts = list(used_amb.values)
            row["AmbulanceGini"] = _gini(counts)

            used_hosp = done["hospital_id"].value_counts()
            row["HospitalGini"] = _gini(list(used_hosp.values))

            # Hospital saturation: % of assignments made to occ >= threshold
            if "hospital_occ_ratio" in done.columns:
                sat = (pd.to_numeric(done["hospital_occ_ratio"], errors="coerce")
                       >= SATURATION_THRESHOLD).sum()
                row["HospSaturation"] = round(sat / n_done * 100, 1)

        # ── LLM reliability (%) — over ALL rows, not just DONE ─────────────────
        if "llm_invalid_json" in df.columns:
            invalid = df["llm_invalid_json"].fillna(False).astype(bool).sum()
            row["ValidJSONRate"] = round((1 - invalid / total) * 100, 1) if total else None
        if "fallback_used" in df.columns:
            fb = df["fallback_used"].fillna(False).astype(bool).sum()
            row["FallbackRate"]  = round(fb / total * 100, 1) if total else None
            row["BLSFallbacks"]  = int(fb)

        rows.append(row)

    cols = ["Scenario", "Strategy"] + METRIC_COLS
    return pd.DataFrame(rows)[cols]


def _read_fleet_sizes(found):
    """Ambulance fleet size per (scenario, strategy) from the ambulance_id space
    in each result file's candidate counts is not stored; instead we infer the
    fleet from the scenario's ambulance file if present, else leave None so the
    Gini falls back to used-units only."""
    # Best-effort: count distinct ambulances that appear across the whole file's
    # candidate pool is not recorded, so we return None (used-units Gini).
    return {k: None for k in found}


# ── Figures ─────────────────────────────────────────────────────────────────────
def _bar(ax, labels, vals, colors, title, pct=False, hline100=False):
    vals = [0 if v is None else v for v in vals]
    bars = ax.bar(range(len(labels)), vals, color=colors, alpha=0.85,
                  edgecolor="white", width=0.6)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    top = max(vals) if vals else 1
    ax.set_ylim(0, max(top * 1.15, 1))
    if hline100:
        ax.axhline(100, color="black", linestyle="--", linewidth=0.8, alpha=0.4)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + top * 0.02,
                f"{val:.1f}{'%' if pct else ''}", ha="center", va="bottom",
                fontsize=8, fontweight="bold")


def figure_per_scenario(metrics, scenario):
    sub = metrics[metrics.Scenario == scenario].set_index("Strategy")
    sub = sub.reindex([s for s in STRATEGY_ORDER if s in sub.index])
    if sub.empty:
        return
    colors = [COLORS.get(s, "#888") for s in sub.index]
    labels = [STRATEGY_LABELS.get(s, s) for s in sub.index]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle(f"{SCENARIO_LABELS.get(scenario, scenario)} \u2014 Greedy / Random / CoT",
                 fontsize=13, fontweight="bold")
    _bar(axes[0], labels, sub["SuccessRate"].tolist(),   colors, "Success Rate (%)", pct=True, hline100=True)
    _bar(axes[1], labels, sub["ALSCompliance"].tolist(), colors, "ALS Compliance (%)", pct=True, hline100=True)
    _bar(axes[2], labels, sub["MeanMission"].tolist(),   colors, "Mean Mission Time (min)")
    plt.tight_layout()
    fname = f"fig_{scenario.lower()}_comparison.png"
    plt.savefig(os.path.join(OUT_DIR, fname), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {fname}")


def figure_degradation(metrics, strategy):
    sub = metrics[metrics.Strategy == strategy].set_index("Scenario")
    sub = sub.reindex([s for s in SCENARIO_ORDER if s in sub.index])
    if sub.empty:
        return
    labels = [SCENARIO_LABELS.get(s, s) for s in sub.index]
    colors = [COLORS.get(strategy, "#2196F3")] * len(sub)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"{STRATEGY_LABELS.get(strategy, strategy)} \u2014 Degradation Across Scenarios",
                 fontsize=13, fontweight="bold")
    _bar(axes[0], labels, sub["FailRate"].tolist(),      colors, "Failure Rate (%)", pct=True)
    _bar(axes[1], labels, sub["ALSCompliance"].tolist(), colors, "ALS Compliance (%)", pct=True, hline100=True)
    _bar(axes[2], labels, sub["MeanMission"].tolist(),   colors, "Mean Mission Time (min)")
    plt.tight_layout()
    fname = f"fig_degradation_{strategy}.png"
    plt.savefig(os.path.join(OUT_DIR, fname), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {fname}")


# ── Combined comparison figures (units shown in titles) ─────────────────────────
# (column, title-with-unit, is_percent, kind)
COMBINED_METRICS = [
    ("SuccessRate",    "Success Rate (%)",        True,  "bar"),
    ("FailRate",       "Failure Rate (%)",        True,  "bar"),
    ("ALSCompliance",  "ALS Compliance (%)",      True,  "bar"),
    ("HospSaturation", "Hospital Saturation (%)", True,  "bar"),
    ("MeanMission",    "Mean Mission (min)",      False, "line"),
    ("MeanETA",        "Mean ETA (min)",          False, "line"),
    ("MeanWait",       "Mean Wait (min)",         False, "line"),
    ("P90_ETA_ALS",    "P90 ETA ALS (min)",       False, "line"),
    ("AmbulanceGini",  "Ambulance Gini (0-1)",    False, "line"),
    ("HospitalGini",   "Hospital Gini (0-1)",     False, "line"),
]


def _panel_bars(ax, metrics, col, title, pct):
    strategies = [s for s in STRATEGY_ORDER if s in metrics.Strategy.unique()]
    scen_present = [s for s in SCENARIO_ORDER if not metrics[metrics.Scenario == s].empty]
    n = len(strategies)
    width = 0.8 / max(n, 1)
    for i, strat in enumerate(strategies):
        vals = []
        for scen in scen_present:
            r = metrics[(metrics.Scenario == scen) & (metrics.Strategy == strat)]
            v = r.iloc[0][col] if not r.empty else None
            vals.append(0.0 if (v is None or (isinstance(v, float) and pd.isna(v))) else float(v))
        xpos = [j + i * width for j in range(len(scen_present))]
        ax.bar(xpos, vals, width=width, label=STRATEGY_LABELS.get(strat, strat),
               color=COLORS.get(strat, "#888"), alpha=0.88, edgecolor="white")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xticks([j + width * (n - 1) / 2 for j in range(len(scen_present))])
    ax.set_xticklabels(scen_present, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    if pct:
        ax.set_ylim(0, 105)
        ax.axhline(100, color="black", linestyle="--", linewidth=0.7, alpha=0.4)


def _panel_lines(ax, metrics, col, title):
    for strat in [s for s in STRATEGY_ORDER if s in metrics.Strategy.unique()]:
        xs, ys = [], []
        for scen in SCENARIO_ORDER:
            r = metrics[(metrics.Scenario == scen) & (metrics.Strategy == strat)]
            if r.empty:
                continue
            v = r.iloc[0][col]
            xs.append(scen)
            ys.append(0.0 if (v is None or (isinstance(v, float) and pd.isna(v))) else float(v))
        if xs:
            ax.plot(xs, ys, marker="o", linewidth=2, markersize=6,
                    label=STRATEGY_LABELS.get(strat, strat), color=COLORS.get(strat, "#888"))
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.tick_params(axis="x", labelsize=9)


def figure_combined_overview(metrics):
    present = [m for m in COMBINED_METRICS if metrics[m[0]].notna().any()]
    n = len(present)
    if n == 0:
        return
    ncols = 4
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
    for ax, (col, title, pct, kind) in zip(axes, present):
        _panel_bars(ax, metrics, col, title, pct) if kind == "bar" else _panel_lines(ax, metrics, col, title)
    for ax in axes[n:]:
        ax.axis("off")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=11, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Strategy Comparison Across Scenarios \u2014 All Metrics (units in titles)",
                 fontsize=15, fontweight="bold", y=1.06)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_combined_overview.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig_combined_overview.png")


def figure_per_metric(metrics):
    for col, title, pct, kind in COMBINED_METRICS:
        if not metrics[col].notna().any():
            continue
        fig, ax = plt.subplots(figsize=(10, 5))
        _panel_bars(ax, metrics, col, title, pct) if kind == "bar" else _panel_lines(ax, metrics, col, title)
        ax.set_xlabel("Scenario", fontsize=10)
        ax.legend(fontsize=10, frameon=False)
        fig.suptitle(f"{title} \u2014 Greedy / Random / CoT", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fname = f"fig_metric_{col.lower()}.png"
        plt.savefig(os.path.join(OUT_DIR, fname), dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved {fname}")


def figure_rates_bars_times_curves(metrics):
    rate_cols = [m for m in COMBINED_METRICS if m[3] == "bar" and metrics[m[0]].notna().any()]
    time_cols = [m for m in COMBINED_METRICS if m[3] == "line" and metrics[m[0]].notna().any()]
    if not rate_cols and not time_cols:
        return
    ncol = max(len(rate_cols), len(time_cols), 1)
    fig, axes = plt.subplots(2, ncol, figsize=(5 * ncol, 9))
    axes = np.atleast_2d(axes)
    if axes.shape[0] == 1:
        axes = axes.reshape(2, -1)
    for j, (col, title, pct, _) in enumerate(rate_cols):
        _panel_bars(axes[0][j], metrics, col, title, pct)
    for j in range(len(rate_cols), ncol):
        axes[0][j].axis("off")
    for j, (col, title, _, _) in enumerate(time_cols):
        _panel_lines(axes[1][j], metrics, col, title)
    for j in range(len(time_cols), ncol):
        axes[1][j].axis("off")
    src = axes[0][0] if rate_cols else axes[1][0]
    h, l = src.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=11, frameon=False,
               bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Rates (bars, %)  vs  Times/Indices (curves) \u2014 Strategy Comparison",
                 fontsize=15, fontweight="bold", y=1.04)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_rates_vs_times.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig_rates_vs_times.png")


# ── Text summary report ────────────────────────────────────────────────────────
def _fmt(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "n/a"
    return f"{v}"


def _units_legend():
    lines = ["UNITS:"]
    for k in METRIC_COLS:
        label, unit = METRIC_UNITS.get(k, (k, ""))
        lines.append(f"    {label:32s} [{unit}]")
    return lines


def _scenario_table_block(metrics, strategies):
    lines = []
    W = 96
    cols = ["SuccessRate", "FailRate", "ALSCompliance", "ALSViolation",
            "MeanETA", "P90_ETA_ALS", "MeanMission", "MeanWait",
            "AmbulanceGini", "HospitalGini", "HospSaturation",
            "ValidJSONRate", "FallbackRate"]
    hdr = ["Succ%", "Fail%", "ALS%", "ALSv%", "ETA", "P90A", "Miss",
           "Wait", "AmbG", "HospG", "HSat%", "JSON%", "Fbk%"]
    for scen in SCENARIO_ORDER:
        sub = metrics[(metrics.Scenario == scen) & (metrics.Strategy.isin(strategies))]
        if sub.empty:
            continue
        lines += ["-" * W, f"  {SCENARIO_LABELS.get(scen, scen)}", "-" * W]
        lines.append("  " + f"{'Strategy':8s} " + " ".join(f"{h:>6s}" for h in hdr))
        for strat in strategies:
            r = sub[sub.Strategy == strat]
            if r.empty:
                continue
            r = r.iloc[0]
            vals = " ".join(f"{_fmt(r[c]):>6}" for c in cols)
            lines.append(f"  {STRATEGY_LABELS.get(strat, strat):8s} " + vals)
        lines.append("")
    return lines


def _averages_block(metrics, strategies):
    lines = [f"  {'Strategy':8s} {'Succ%':>7s} {'Fail%':>7s} {'Miss(min)':>10s} "
             f"{'Wait(min)':>10s} {'ALS%':>7s} {'AmbGini':>8s} {'HospGini':>9s}"]
    for strat in strategies:
        sub = metrics[metrics.Strategy == strat]
        if sub.empty:
            continue
        def am(c):
            s = sub[c].dropna()
            return round(s.mean(), 2) if len(s) else None
        lines.append(
            f"  {STRATEGY_LABELS.get(strat, strat):8s} "
            f"{_fmt(am('SuccessRate')):>7} {_fmt(am('FailRate')):>7} "
            f"{_fmt(am('MeanMission')):>10} {_fmt(am('MeanWait')):>10} "
            f"{_fmt(am('ALSCompliance')):>7} {_fmt(am('AmbulanceGini')):>8} "
            f"{_fmt(am('HospitalGini')):>9}")
    return lines


def write_summary_report(metrics, path):
    W = 96
    lines = ["=" * W, "  EMS SIMULATION — EVALUATION SUMMARY".center(W), "=" * W, ""]
    lines.append(f"Result files evaluated : {len(metrics)}")
    lines.append(f"Scenarios              : {', '.join(sorted(metrics.Scenario.unique()))}")
    lines.append(f"Strategies             : "
                 f"{', '.join(s for s in STRATEGY_ORDER if s in metrics.Strategy.unique())}")
    lines.append("")
    lines += _units_legend()
    lines.append("")

    lines += ["#" * W, "  TABLE 1 — RULE-BASED BASELINES (GREEDY vs RANDOM)".center(W), "#" * W, ""]
    lines += _scenario_table_block(metrics, BASELINE_ORDER)
    lines += ["=" * W, "  BASELINE AVERAGES ACROSS ALL SCENARIOS".center(W), "=" * W]
    lines += _averages_block(metrics, BASELINE_ORDER)
    lines.append("")

    lines += ["#" * W, "  TABLE 2 — LLM STRATEGY (CoT) ACROSS ALL SCENARIOS".center(W), "#" * W, ""]
    lines += _scenario_table_block(metrics, ["cot"])
    lines += ["=" * W, "  CoT AVERAGES ACROSS ALL SCENARIOS".center(W), "=" * W]
    lines += _averages_block(metrics, ["cot"])
    lines.append("")

    lines += [
        "Column key (with units):",
        "  Succ%/Fail% = success/failure rate [%]   ALS%/ALSv% = ALS compliance/violation [%]",
        "  ETA/P90A/Miss/Wait = mean ETA / P90 ETA(ALS) / mean mission / mean wait [min]",
        "  AmbG/HospG = ambulance/hospital workload Gini [0-1]   HSat% = hospital saturation [%]",
        "  JSON%/Fbk% = valid-JSON / fallback rate [%]",
        "=" * W,
    ]
    text = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 70)
    print("  EMS EVALUATION (greedy / random / cot)")
    print("=" * 70)

    found = discover_result_files()
    if not found:
        print("\nNo result files found. Run baselines.py and llm_agent.py cot first.")
        raise SystemExit(0)

    print(f"\nFound {len(found)} result file(s):")
    for (scen, strat), fpath in sorted(found.items()):
        print(f"  {scen:4s} {strat:8s} -> {os.path.basename(fpath)}")

    fleet_sizes = _read_fleet_sizes(found)
    metrics = compute_metrics(found, fleet_sizes)
    metrics = metrics.sort_values(["Scenario", "Strategy"]).reset_index(drop=True)

    baselines = metrics[metrics.Strategy.isin(BASELINE_ORDER)].reset_index(drop=True)
    cot       = metrics[metrics.Strategy == "cot"].reset_index(drop=True)

    metrics.to_csv(os.path.join(BASE, "metrics_table.csv"), index=False)
    baselines.to_csv(os.path.join(BASE, "metrics_baselines.csv"), index=False)
    cot.to_csv(os.path.join(BASE, "metrics_cot.csv"), index=False)

    print("\n=== UNITS ===")
    for k in METRIC_COLS:
        label, unit = METRIC_UNITS[k]
        print(f"  {label:32s} [{unit}]")

    print("\n=== TABLE 1: RULE-BASED BASELINES (greedy + random) ===")
    print(baselines.to_string(index=False) if not baselines.empty else "  (none)")
    print("\n=== TABLE 2: LLM STRATEGY (cot) ===")
    print(cot.to_string(index=False) if not cot.empty else "  (no cot results found)")

    print("\n--- Per-scenario comparison figures ---")
    for scen in SCENARIO_ORDER:
        figure_per_scenario(metrics, scen)

    print("\n--- Per-strategy degradation figures ---")
    for strat in [s for s in STRATEGY_ORDER if s in metrics.Strategy.unique()]:
        figure_degradation(metrics, strat)

    print("\n--- Combined comparison figures ---")
    figure_combined_overview(metrics)
    figure_per_metric(metrics)
    figure_rates_bars_times_curves(metrics)

    write_summary_report(metrics, os.path.join(BASE, "summary_report.txt"))

    print("\nDone.")
    print("  Baselines table : metrics_baselines.csv")
    print("  CoT table       : metrics_cot.csv")
    print("  Combined table  : metrics_table.csv")
    print("  Report          : summary_report.txt  (includes units legend)")
    print("  Figures         : figures/")