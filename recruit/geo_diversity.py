"""Geography-linked diversity projection.

Instead of comparing a generic patient pool to the national census, this projects
the demographics you would actually recruit *given your top-ranked sites* (weighted
by their enrollment allocation) and compares that to the national benchmark. The
DEI gap then reflects the site-selection decisions the tool just made.

# ponytail: allocation-weighted average of per-state census; swap for real per-site
# RWD demographics (OMOP/FHIR) when available.
"""
from __future__ import annotations

import json
from pathlib import Path

from recruit.diversity import compare_proportions
from recruit.intl_benchmark import US, resolve_country, load_country_benchmark

_STATE_BENCHMARK_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "benchmarks" / "us_census_by_state.json"
)

_DIMS = ("race", "ethnicity", "sex", "age_band")


def load_state_benchmark(path: str | Path | None = None) -> dict:
    """Load the per-state census benchmark JSON."""
    p = Path(path) if path else _STATE_BENCHMARK_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def _state_dim_dist(state_entry: dict, defaults: dict, dim: str) -> dict:
    """Distribution for one dimension of one state, falling back to national default."""
    if dim in state_entry:
        return state_entry[dim]
    if dim == "sex":
        return defaults.get("_default_sex", {})
    if dim == "age_band":
        return defaults.get("_default_age_band", {})
    return {}


def projected_demographics(
    allocation: list[dict],
    state_benchmark: dict,
) -> tuple[dict[str, dict], list[str], list[str]]:
    """Allocation-weighted demographic projection across recruited geographies.

    Args:
        allocation: List of dicts with "geography" (state name) and "allocated_n",
            e.g. project_enrollment(...)["top_sites"].
        state_benchmark: Loaded us_census_by_state.json.

    Returns:
        (projected_prop_by_dim, covered_states, excluded_geographies)
        projected_prop_by_dim: {dim: {group: proportion}}.
    """
    states = state_benchmark.get("states", {})

    covered: list[str] = []
    excluded: list[str] = []
    # dim -> group -> weighted sum; plus per-dim total weight (states may differ)
    acc: dict[str, dict[str, float]] = {d: {} for d in _DIMS}
    weight_total = 0.0

    for entry in allocation:
        geo = entry.get("geography", "")
        weight = float(entry.get("allocated_n", 0) or 0)
        if weight <= 0:
            continue
        state_entry = states.get(geo)
        if state_entry is None:
            excluded.append(geo)
            continue
        covered.append(geo)
        weight_total += weight
        for dim in _DIMS:
            dist = _state_dim_dist(state_entry, state_benchmark, dim)
            for group, pct in dist.items():
                acc[dim][group] = acc[dim].get(group, 0.0) + weight * float(pct)

    if weight_total <= 0:
        return {}, covered, excluded

    projected = {
        dim: {g: round(s / weight_total, 4) for g, s in groups.items()}
        for dim, groups in acc.items()
        if groups
    }
    return projected, covered, excluded


def _group_by_country(allocation: list[dict]) -> dict[str, list[dict]]:
    """Split allocation entries by the country their geography resolves to."""
    groups: dict[str, list[dict]] = {}
    for entry in allocation:
        country = resolve_country(entry.get("geography", ""))
        groups.setdefault(country, []).append(entry)
    return groups


def _states_view(country_file: dict, geos: list[str]) -> dict:
    """A projected_demographics-compatible benchmark for a non-US country.

    Ensures every geography in this country's allocation has a `states` entry,
    falling back to the country's national distribution for unlisted
    provinces/regions (and for the country name itself), so nothing is excluded.
    """
    states = dict(country_file.get("states", {}))
    national = country_file.get("national", {})
    for geo in geos:
        if geo not in states:
            states[geo] = national
    return {
        "states": states,
        "_default_sex": country_file.get("_default_sex", {}),
        "_default_age_band": country_file.get("_default_age_band", {}),
    }


def _country_block(
    country: str,
    group: list[dict],
    state_benchmark: dict,
    national_benchmark: dict,
    threshold: float,
) -> dict:
    """Per-country diversity block: project this country's sites vs its own census."""
    if country == US:
        bench_view = state_benchmark
        national = national_benchmark
        label = "United States"
    else:
        country_file = load_country_benchmark(country)
        geos = [e.get("geography", "") for e in group]
        bench_view = _states_view(country_file, geos)
        national = country_file.get("national", {})
        label = country if country != "GENERIC" else "Other countries"

    projected, covered, excluded = projected_demographics(group, bench_view)
    weight = sum(float(e.get("allocated_n", 0) or 0) for e in group if e.get("geography", "") in covered)

    if not projected:
        return {
            "country": country,
            "label": label,
            "covered": covered,
            "excluded": excluded,
            "weight": weight,
            "overall_score": None,
            "dimensions": {},
            "underserved_groups": [],
        }

    result = compare_proportions(projected, national, threshold)
    underserved = [{**u, "country": label} for u in result.get("underserved_groups", [])]
    return {
        "country": country,
        "label": label,
        "covered": covered,
        "excluded": excluded,
        "weight": weight,
        "overall_score": result.get("overall_score"),
        "dimensions": result.get("dimensions", {}),
        "underserved_groups": underserved,
    }


def geography_diversity_gap(
    allocation: list[dict],
    state_benchmark: dict,
    national_benchmark: dict,
    threshold: float = 0.05,
) -> dict:
    """Diversity gap of the projected recruited population, per country.

    Each geography is compared to *its own* country's national census
    (per-country-national logic): US sites vs the disease-blended US benchmark,
    non-US sites vs their own country census (loaded from intl_benchmark, with a
    generic fallback so no geography is excluded). The per-country blocks live in
    `regions`; the top-level fields are an enrollment-weighted aggregate kept in
    the same shape as diversity.representativeness() so existing consumers work
    unchanged.
    """
    groups = _group_by_country(allocation)
    regions = [
        _country_block(country, group, state_benchmark, national_benchmark, threshold)
        for country, group in groups.items()
    ]

    covered: list[str] = [g for blk in regions for g in blk["covered"]]
    excluded: list[str] = [g for blk in regions for g in blk["excluded"]]
    underserved: list[dict] = [u for blk in regions for u in blk["underserved_groups"]]

    scored = [blk for blk in regions if blk["overall_score"] is not None and blk["weight"] > 0]
    if not scored:
        return {
            "dimensions": {},
            "overall_score": None,
            "underserved_groups": [],
            "covered_states": covered,
            "excluded_geographies": excluded,
            "regions": regions,
            "note": (
                "No demographic benchmark matched the ranked geographies. "
                "Geography-linked diversity unavailable for this query."
            ),
        }

    total_weight = sum(blk["weight"] for blk in scored)
    overall_score = round(
        sum(blk["overall_score"] * blk["weight"] for blk in scored) / total_weight, 4
    )
    # Top-level dimensions = the dominant (highest-weight) country, for legacy display.
    dominant = max(scored, key=lambda b: b["weight"])

    note = (
        "Projected from your top-ranked sites' demographics, weighted by enrollment "
        "allocation, each compared to its own country's national census "
        "(per-country-national). Underrepresentation reflects site selection. "
        "Score is the enrollment-weighted mean across countries."
    )
    if len(scored) > 1 or any(blk["country"] != US for blk in scored):
        note += (
            " Non-US benchmarks are crosswalked to the US Census race/ethnicity "
            "scheme and are approximate."
        )

    return {
        "dimensions": dominant["dimensions"],
        "overall_score": overall_score,
        "underserved_groups": underserved,
        "covered_states": covered,
        "excluded_geographies": excluded,
        "regions": regions,
        "note": note,
    }
