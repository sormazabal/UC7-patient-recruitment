"""Enrollment projection: allocate target-N across top sites and estimate time-to-target.

# ponytail: deterministic projection based on historical median rates;
# replace with MedGAN/HINT-style generative model when per-site RWD is available.
"""
from __future__ import annotations

import math
import pandas as pd


def project_enrollment(
    ranked_sites: pd.DataFrame,
    target_n: int,
    hist_rate: float | None,
    top_k: int = 10,
    eligibility_rate: float = 0.30,
    enroll_per_site_per_month: float | None = None,
) -> dict:
    """Estimate enrollment timeline and site allocation.

    Args:
        ranked_sites: Output of rank_sites(), sorted by score descending.
        target_n: Required number of enrolled patients.
        hist_rate: Historical completion rate (0-1) from CT.gov precedents.
        top_k: Number of top-ranked sites to include.
        eligibility_rate: Fraction of screened patients expected eligible.
            Defaults to 0.30 (conservative generic estimate).
        enroll_per_site_per_month: Override for monthly enrollment per site.
            If None, estimated from median_enrollment / 18 months (generic trial duration).

    Returns:
        Dict with allocation table, screening need, and months-to-target estimate.
    """
    if ranked_sites.empty or target_n <= 0:
        return {
            "top_sites": [],
            "target_n": target_n,
            "screen_needed": 0,
            "months_to_target": None,
            "eligibility_rate": eligibility_rate,
            "note": "No site data available.",
        }

    top = ranked_sites.head(top_k).copy()
    total_score = top["score"].sum()

    # Proportional allocation by score
    if total_score > 0:
        top["allocated_n"] = (top["score"] / total_score * target_n).round().astype(int)
    else:
        top["allocated_n"] = math.ceil(target_n / len(top))

    # Trim rounding error on total
    diff = target_n - int(top["allocated_n"].sum())
    if diff != 0 and not top.empty:
        top.iloc[0, top.columns.get_loc("allocated_n")] += diff

    # Screening need
    screen_needed = math.ceil(target_n / max(eligibility_rate, 0.01))

    # Monthly enrollment rate per site
    if enroll_per_site_per_month is None:
        med_enroll = top["median_enrollment"].median() if "median_enrollment" in top.columns else 30
        enroll_per_site_per_month = max(med_enroll / 18, 1.0)

    total_monthly_capacity = enroll_per_site_per_month * len(top)
    months_to_target = math.ceil(target_n / max(total_monthly_capacity, 0.1))

    geo_col = ranked_sites.columns[0]  # first col is the groupby key (e.g. "state")
    site_list = []
    for _, row in top.iterrows():
        site_list.append({
            "geography": row.get(geo_col, ""),
            "score": float(row.get("score", 0)),
            "n_trials": int(row.get("n_trials", 0)),
            "completion_rate": round(float(row.get("completion_rate", 0)), 3),
            "total_enrollment": int(row.get("total_enrollment", 0)),
            "allocated_n": int(row.get("allocated_n", 0)),
            "lat": row.get("mean_lat"),
            "lon": row.get("mean_lon"),
        })

    return {
        "top_sites": site_list,
        "target_n": target_n,
        "screen_needed": screen_needed,
        "months_to_target": months_to_target,
        "eligibility_rate": eligibility_rate,
        "enroll_per_site_per_month": round(enroll_per_site_per_month, 1),
        "hist_completion_rate": hist_rate,
        "note": (
            "Site-level enrollment is estimated from trial-level CT.gov data. "
            "Per-site breakdown requires real-world data (Phase 4+)."
        ),
    }
