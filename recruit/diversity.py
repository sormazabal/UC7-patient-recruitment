"""Diversity gap analysis: compare patient pool demographics to a reference benchmark.

Reads Synthea FHIR R4 bundles with US Core race/ethnicity extensions and computes
per-dimension representativeness scores.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

_BENCHMARK_PATH = Path(__file__).resolve().parent.parent / "data" / "benchmarks" / "us_census.json"
_DISEASE_PRIORS_PATH = Path(__file__).resolve().parent.parent / "data" / "benchmarks" / "disease_priors.json"
_SYNTHEA_DIR = Path(__file__).resolve().parent.parent / "data" / "synthea"

_RACE_URL = "http://hl7.org/fhir/us/core/StructureDefinition/us-core-race"
_ETHNICITY_URL = "http://hl7.org/fhir/us/core/StructureDefinition/us-core-ethnicity"

_AGE_BANDS = [
    ("18-29", 18, 29),
    ("30-44", 30, 44),
    ("45-59", 45, 59),
    ("60-74", 60, 74),
    ("75+", 75, 150),
]


def _age_band(birth_date: str) -> str:
    try:
        bday = date.fromisoformat(birth_date)
        today = date.today()
        age = (today - bday).days // 365
    except (ValueError, TypeError):
        return "Unknown"
    for label, lo, hi in _AGE_BANDS:
        if lo <= age <= hi:
            return label
    return "Unknown"


def _extract_extension_text(extensions: list[dict], url: str) -> str:
    for ext in extensions or []:
        if ext.get("url") == url:
            for sub in ext.get("extension", []):
                if sub.get("url") == "text":
                    return sub.get("valueString", "Unknown")
    return "Unknown"


def load_pool_demographics(synthea_dir: str | Path | None = None) -> pd.DataFrame:
    """Load Synthea FHIR bundles and extract demographics.

    Returns DataFrame with columns: patient_id, gender, age_band, race, ethnicity.
    """
    directory = Path(synthea_dir) if synthea_dir else _SYNTHEA_DIR
    records = []

    for fpath in directory.glob("*.json"):
        try:
            bundle = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception:
            continue

        for entry in bundle.get("entry", []):
            resource = entry.get("resource", {})
            if resource.get("resourceType") != "Patient":
                continue

            pid = resource.get("id", fpath.stem)
            gender = resource.get("gender", "unknown")
            birth_date = resource.get("birthDate", "")
            extensions = resource.get("extension", [])

            race = _extract_extension_text(extensions, _RACE_URL)
            ethnicity = _extract_extension_text(extensions, _ETHNICITY_URL)

            records.append({
                "patient_id": pid,
                "gender": gender,
                "age_band": _age_band(birth_date),
                "race": race,
                "ethnicity": ethnicity,
            })

    if not records:
        return pd.DataFrame(columns=["patient_id", "gender", "age_band", "race", "ethnicity"])
    return pd.DataFrame(records)


def load_benchmark(path: str | Path | None = None) -> dict:
    """Load the US Census reference benchmark JSON."""
    p = Path(path) if path else _BENCHMARK_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def load_disease_priors(path: str | Path | None = None) -> dict:
    """Load the disease-specific epidemiology priors JSON."""
    p = Path(path) if path else _DISEASE_PRIORS_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def lookup_disease_prior(indication: str, priors: dict) -> dict | None:
    """Case-insensitive lookup of a disease prior; None if not found."""
    needle = indication.strip().lower()
    for key, val in priors.get("diseases", {}).items():
        if key.lower() == needle:
            return val
    return None


def blend_benchmark(census: dict, prior: dict | None) -> dict:
    """Return census with any dimension present in prior replaced wholesale."""
    if not prior:
        return census
    _dims = {"race", "ethnicity", "sex", "age_band"}
    blended = dict(census)
    for dim in _dims:
        if dim in prior:
            blended[dim] = prior[dim]
    return blended


def _total_variation_distance(p: dict, q: dict) -> float:
    """TVD = 0.5 * sum |p_i - q_i| over union of keys."""
    all_keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in all_keys)


def _proportions(series: pd.Series) -> dict:
    counts = series.value_counts()
    total = len(series)
    return {k: round(v / total, 4) for k, v in counts.items()} if total else {}


def compare_proportions(
    pool_prop_by_dim: dict[str, dict],
    benchmark: dict,
    threshold: float = 0.05,
) -> dict:
    """Score observed-vs-benchmark proportions across diversity dimensions.

    Shared core for both the patient-pool path (representativeness) and the
    geography-projected path (geo_diversity). Operates purely on proportions so
    it has no dependency on how the proportions were derived.

    Args:
        pool_prop_by_dim: {dim_name: {group: proportion}} for the observed/projected pool.
            Expected dim_names: race, ethnicity, sex, age_band.
        benchmark: Reference benchmark with keys race/ethnicity/sex/age_band.
        threshold: Flag a group as underserved when pool_pct < bench_pct - threshold.

    Returns:
        Dict with dimensions, gaps, overall_score, underserved_groups.
    """
    # benchmark uses "sex"; pool dimension is also "sex" here (callers normalize).
    ref_by_dim = {
        "race": benchmark.get("race", {}),
        "ethnicity": benchmark.get("ethnicity", {}),
        "sex": benchmark.get("sex", {}),
        "age_band": benchmark.get("age_band", {}),
    }

    dimensions = {}
    tvd_sum = 0.0
    underserved: list[dict] = []

    for dim_name, ref in ref_by_dim.items():
        pool_prop = pool_prop_by_dim.get(dim_name)
        if pool_prop is None:
            continue
        all_groups = set(ref) | set(pool_prop)

        gaps = {}
        for group in sorted(all_groups):
            pool_pct = pool_prop.get(group, 0.0)
            bench_pct = ref.get(group, 0.0)
            gap = round(pool_pct - bench_pct, 4)
            gaps[group] = {
                "pool_pct": round(pool_pct, 4),
                "benchmark_pct": round(bench_pct, 4),
                "gap": gap,
            }
            if pool_pct < bench_pct - threshold:
                underserved.append({
                    "dimension": dim_name,
                    "group": group,
                    "pool_pct": round(pool_pct, 4),
                    "benchmark_pct": round(bench_pct, 4),
                    "gap": gap,
                })

        tvd = _total_variation_distance(pool_prop, ref)
        tvd_sum += tvd
        dimensions[dim_name] = {
            "pool": pool_prop,
            "benchmark": ref,
            "gaps": gaps,
            "tvd": round(tvd, 4),
            "dim_score": round(1 - tvd, 4),
        }

    n_dims = max(len(dimensions), 1)
    overall_score = round(1 - tvd_sum / n_dims, 4)

    return {
        "dimensions": dimensions,
        "overall_score": max(0.0, overall_score),
        "underserved_groups": underserved,
        "note": (
            "Score = 1 - mean(Total Variation Distance) across dimensions. "
            "1.0 = perfectly representative; 0.0 = maximally unrepresentative."
        ),
    }


def representativeness(
    pool_df: pd.DataFrame,
    benchmark: dict,
    threshold: float = 0.05,
) -> dict:
    """Compute diversity gap analysis from a patient pool DataFrame.

    Args:
        pool_df: Patient pool from load_pool_demographics().
        benchmark: Reference benchmark dict from load_benchmark().
        threshold: Gap threshold to flag a group as underserved.

    Returns:
        Dict with dimensions, gaps, overall_score, underserved_groups, pool_size.
    """
    if pool_df.empty:
        return {
            "dimensions": {},
            "overall_score": 0.0,
            "underserved_groups": [],
            "note": "Empty patient pool.",
        }

    # Map DataFrame columns to benchmark dimension names ("gender" -> "sex").
    col_for_dim = {"race": "race", "ethnicity": "ethnicity", "sex": "gender", "age_band": "age_band"}
    pool_prop_by_dim = {
        dim: _proportions(pool_df[col])
        for dim, col in col_for_dim.items()
        if col in pool_df.columns
    }

    result = compare_proportions(pool_prop_by_dim, benchmark, threshold)
    result["pool_size"] = len(pool_df)
    return result
