"""Site/geography ranking from ClinicalTrials.gov location data.

CAVEAT: CT.gov provides trial-level enrollment totals, not per-site breakdown.
Site ranking here is a geography frequency + completion proxy, not true
per-site enrollment prediction. Stated plainly in the UI.
# ponytail: weighted heuristic; swap for gradient-boosted model when real per-site RWD lands.
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from recruit.retrieval import nct_id, overall_status, enrollment_count

_TERMINAL = {"COMPLETED", "TERMINATED", "WITHDRAWN", "SUSPENDED"}


def site_rationale(row, rank: int) -> str:
    """One-line, plain-language explanation of why a geography ranked where it did.

    Built only from the features that drive the score, so a clinician can read and
    trust the ranking without inspecting the weights.
    """
    n_trials = int(row.get("n_trials", 0) or 0)
    cr = float(row.get("completion_rate", 0) or 0)
    total_enroll = int(row.get("total_enrollment", 0) or 0)

    parts = [f"{n_trials} precedent trial{'s' if n_trials != 1 else ''}"]
    if row.get("n_terminal", 0):
        parts.append(f"{cr:.0%} completion")
    if total_enroll:
        parts.append(f"{total_enroll:,} total enrolled")
    return f"Ranked #{rank}: " + ", ".join(parts) + "."


def extract_sites(trials: list[dict]) -> pd.DataFrame:
    """Parse location records from CT.gov trials into a flat DataFrame.

    Returns one row per (trial, location) with columns:
    nct_id, status, enrollment, facility, city, state, country, lat, lon.
    """
    rows = []
    for trial in trials:
        tid = nct_id(trial)
        status = overall_status(trial)
        enroll = enrollment_count(trial)

        locations = (
            trial.get("protocolSection", {})
            .get("contactsLocationsModule", {})
            .get("locations", [])
        )
        for loc in locations:
            geo = loc.get("geoPoint", {})
            rows.append({
                "nct_id": tid,
                "status": status,
                "enrollment": enroll,
                "facility": loc.get("facility", ""),
                "city": loc.get("city", ""),
                "state": loc.get("state", ""),
                "country": loc.get("country", ""),
                "lat": geo.get("lat"),
                "lon": geo.get("lon"),
            })

    if not rows:
        return pd.DataFrame(columns=[
            "nct_id", "status", "enrollment", "facility",
            "city", "state", "country", "lat", "lon",
        ])
    return pd.DataFrame(rows)


def rank_sites(
    sites_df: pd.DataFrame,
    by: str = "state",
    weights: dict | None = None,
) -> pd.DataFrame:
    """Aggregate sites by geography and produce a ranked score 0-100.

    Scoring features (all normalized 0-1, then weighted sum):
    - n_trials: number of distinct trials at this geography
    - completion_rate: COMPLETED / terminal trials at this geo
    - total_enrollment: sum of trial enrollment counts
    - median_enrollment: median enrollment per trial

    Returns DataFrame sorted by score descending with mean lat/lon for mapping.
    """
    if sites_df.empty:
        return pd.DataFrame()

    w = weights or {"n_trials": 0.35, "completion_rate": 0.35, "total_enrollment": 0.20, "median_enrollment": 0.10}

    df = sites_df.copy()
    df["is_terminal"] = df["status"].isin(_TERMINAL)
    df["is_completed"] = df["status"] == "COMPLETED"
    df["enrollment"] = pd.to_numeric(df["enrollment"], errors="coerce").fillna(0)

    group_col = by if by in df.columns else "state"
    # Coalesce: use country as fallback when state is missing so real geography
    # is preserved instead of collapsing into an "Unknown" mega-bucket.
    if group_col == "state" and "country" in df.columns:
        df[group_col] = df[group_col].replace("", pd.NA).fillna(df["country"])
    df[group_col] = df[group_col].fillna("Unknown").replace("", "Unknown")

    agg = df.groupby(group_col).agg(
        n_trials=("nct_id", "nunique"),
        n_terminal=("is_terminal", "sum"),
        n_completed=("is_completed", "sum"),
        total_enrollment=("enrollment", "sum"),
        median_enrollment=("enrollment", "median"),
        mean_lat=("lat", "mean"),
        mean_lon=("lon", "mean"),
        city_sample=("city", lambda x: x.iloc[0] if len(x) else ""),
        country_sample=("country", lambda x: x.iloc[0] if len(x) else ""),
    ).reset_index()

    agg["completion_rate"] = (
        agg["n_completed"] / agg["n_terminal"].replace(0, np.nan)
    ).fillna(0.0)

    def _norm(series: pd.Series) -> pd.Series:
        mn, mx = series.min(), series.max()
        if mx == mn:
            return pd.Series([0.5] * len(series), index=series.index)
        return (series - mn) / (mx - mn)

    score = pd.Series(0.0, index=agg.index)
    for feat, weight in w.items():
        if feat in agg.columns:
            score += weight * _norm(agg[feat])

    agg["score"] = (score * 100).round(1)
    ranked = agg.sort_values("score", ascending=False).reset_index(drop=True)
    # Drop residual "Unknown" bucket — it is missing data, not a real geography.
    # Keep it only if it's all we have (nothing else to show).
    filtered = ranked[ranked[group_col] != "Unknown"]
    final = (filtered if not filtered.empty else ranked).reset_index(drop=True)
    # Plain-language rationale per site, numbered by final rank (interpretability).
    final["rationale"] = [site_rationale(row, rank=i + 1) for i, row in final.iterrows()]
    return final
