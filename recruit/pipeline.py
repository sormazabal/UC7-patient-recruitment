"""Orchestrator: fetch -> rank sites -> project enrollment -> diversity -> outreach."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from recruit.retrieval import fetch_trials, historical_success_rate
from recruit.sites import extract_sites, rank_sites
from recruit.enrollment import project_enrollment
from recruit.diversity import (
    load_pool_demographics, load_benchmark, representativeness,
    load_disease_priors, lookup_disease_prior, blend_benchmark,
)
from recruit.geo_diversity import load_state_benchmark, geography_diversity_gap
from recruit.outreach import recommend_outreach

_SYNTHEA_DIR = Path(__file__).resolve().parent.parent / "data" / "synthea"
_BENCHMARK_PATH = Path(__file__).resolve().parent.parent / "data" / "benchmarks" / "us_census.json"


@dataclass
class RecruitmentReport:
    indication: str
    phase: str
    target_n: int

    # Step 1: precedents
    n_trials_found: int = 0
    hist_completion_rate: float | None = None
    hist_stats: dict = field(default_factory=dict)

    # Step 2: site ranking
    ranked_sites: list[dict] = field(default_factory=list)
    sites_note: str = ""

    # Step 3: enrollment projection
    enrollment: dict = field(default_factory=dict)

    # Step 4: diversity (primary = geography-linked; pool = optional Synthea overlay)
    diversity: dict = field(default_factory=dict)
    diversity_pool: dict = field(default_factory=dict)

    # Step 5: outreach
    outreach: dict = field(default_factory=dict)


def optimize_recruitment(
    indication: str,
    phase: str = "Phase 2",
    target_n: int = 200,
    max_trials: int = 100,
    top_k_sites: int = 10,
    synthea_dir: str | Path | None = None,
    llm=None,
) -> RecruitmentReport:
    """Run the full UC7 recruitment optimization pipeline.

    Returns a RecruitmentReport dataclass with results from all four capabilities.
    """
    report = RecruitmentReport(indication=indication, phase=phase, target_n=target_n)

    # 1. Fetch precedent trials (phase-filtered)
    trials = fetch_trials(indication, max_results=max_trials, phase=phase)
    report.n_trials_found = len(trials)
    hist_rate, hist_stats = historical_success_rate(trials)
    report.hist_completion_rate = hist_rate
    report.hist_stats = hist_stats

    # 2. Site ranking
    sites_df = extract_sites(trials)
    if not sites_df.empty:
        ranked_df = rank_sites(sites_df, by="state")
        report.ranked_sites = ranked_df.to_dict(orient="records")
        report.sites_note = (
            f"Ranked {len(ranked_df)} states/regions from {len(sites_df)} location records "
            f"across {report.n_trials_found} precedent trials."
        )
    else:
        report.sites_note = "No location data found in precedent trials."

    # 3. Enrollment projection
    import pandas as pd
    ranked_pd = pd.DataFrame(report.ranked_sites) if report.ranked_sites else pd.DataFrame()
    report.enrollment = project_enrollment(
        ranked_pd, target_n, hist_rate, top_k=top_k_sites
    )

    # 4a. Geography-linked diversity (primary): demographics implied by the ranked
    #     sites' states, weighted by enrollment allocation, vs disease-blended benchmark.
    national_benchmark = load_benchmark(_BENCHMARK_PATH)
    _prior = lookup_disease_prior(indication, load_disease_priors())
    effective_benchmark = blend_benchmark(national_benchmark, _prior)
    allocation = report.enrollment.get("top_sites", [])
    state_benchmark = load_state_benchmark()
    report.diversity = geography_diversity_gap(allocation, state_benchmark, effective_benchmark)

    # 4b. Synthea pool (optional secondary overlay): screened-pool demographics if present.
    sdir = Path(synthea_dir) if synthea_dir else _SYNTHEA_DIR
    if sdir.exists() and any(sdir.glob("*.json")):
        pool_df = load_pool_demographics(sdir)
        report.diversity_pool = representativeness(pool_df, effective_benchmark)
    else:
        report.diversity_pool = {
            "dimensions": {},
            "overall_score": None,
            "underserved_groups": [],
            "note": (
                "No synthetic patient pool found (optional overlay). Run "
                "scripts/generate_synthea_patients.py to add a screened-pool view."
            ),
        }

    # 5. Outreach recommendations target the geography-driven gaps.
    underserved = report.diversity.get("underserved_groups", [])
    report.outreach = recommend_outreach(underserved, indication, phase, llm=llm)

    return report
