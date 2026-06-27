"""Offline self-check for UC7 recruit modules. No network, no real LLM.

Run from UC7/ directory:
    python test_uc7.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ── fixtures ──────────────────────────────────────────────────────────────────

def _mock_trial(nct: str, status: str, enrollment: int, locations: list[dict]) -> dict:
    return {
        "protocolSection": {
            "identificationModule": {"nctId": nct},
            "statusModule": {"overallStatus": status},
            "designModule": {"enrollmentInfo": {"count": enrollment}},
            "contactsLocationsModule": {"locations": locations},
        }
    }


MOCK_TRIALS = [
    _mock_trial("NCT001", "COMPLETED", 120, [
        {"facility": "Hosp A", "city": "Boston", "state": "Massachusetts", "country": "United States",
         "geoPoint": {"lat": 42.36, "lon": -71.06}},
        {"facility": "Hosp B", "city": "Cambridge", "state": "Massachusetts", "country": "United States",
         "geoPoint": {"lat": 42.37, "lon": -71.10}},
    ]),
    _mock_trial("NCT002", "COMPLETED", 80, [
        {"facility": "Clinic C", "city": "Chicago", "state": "Illinois", "country": "United States",
         "geoPoint": {"lat": 41.88, "lon": -87.63}},
    ]),
    _mock_trial("NCT003", "TERMINATED", 30, [
        {"facility": "Site D", "city": "Chicago", "state": "Illinois", "country": "United States",
         "geoPoint": {"lat": 41.88, "lon": -87.63}},
    ]),
    _mock_trial("NCT004", "RECRUITING", 0, []),  # non-terminal, no locations
]


# ── test: site ranking ────────────────────────────────────────────────────────

def test_rank_sites():
    from recruit.sites import extract_sites, rank_sites

    sites_df = extract_sites(MOCK_TRIALS)
    assert not sites_df.empty, "extract_sites returned empty DataFrame"
    assert "state" in sites_df.columns
    assert len(sites_df) == 4, f"Expected 4 location rows, got {len(sites_df)}"

    ranked = rank_sites(sites_df, by="state")
    assert not ranked.empty, "rank_sites returned empty DataFrame"
    assert "score" in ranked.columns

    # Massachusetts has 2 completed trials (120+80 = 200 enrollment); should outscore Illinois
    states = ranked["state"].tolist()
    assert states[0] == "Massachusetts", (
        f"Expected Massachusetts first (more trials + higher completion), got {states[0]}"
    )

    # Scores must be in [0, 100]
    assert ranked["score"].between(0, 100).all(), "Scores outside [0, 100]"

    print("  PASS test_rank_sites")


# ── test: enrollment projection ───────────────────────────────────────────────

def test_project_enrollment():
    import pandas as pd
    from recruit.sites import extract_sites, rank_sites
    from recruit.enrollment import project_enrollment

    sites_df = extract_sites(MOCK_TRIALS)
    ranked = rank_sites(sites_df, by="state")
    proj = project_enrollment(ranked, target_n=100, hist_rate=0.80, eligibility_rate=0.30)

    assert proj["target_n"] == 100
    assert proj["screen_needed"] > 100, "Screen needed must exceed target_n"
    assert proj["months_to_target"] is not None and proj["months_to_target"] > 0
    assert isinstance(proj["top_sites"], list) and len(proj["top_sites"]) > 0

    total_alloc = sum(s["allocated_n"] for s in proj["top_sites"])
    assert total_alloc == 100, f"Allocation sum {total_alloc} != target 100"

    print("  PASS test_project_enrollment")


# ── test: diversity representativeness ───────────────────────────────────────

def test_representativeness():
    import pandas as pd
    from recruit.diversity import representativeness

    # Plant a clear gap: very few Black or African American patients
    pool_df = pd.DataFrame([
        {"patient_id": f"p{i}", "gender": "male", "age_band": "45-59",
         "race": "White", "ethnicity": "Not Hispanic or Latino"}
        for i in range(80)
    ] + [
        {"patient_id": f"p{i+80}", "gender": "female", "age_band": "30-44",
         "race": "Black or African American", "ethnicity": "Not Hispanic or Latino"}
        for i in range(2)    # only 2% vs ~13.4% benchmark -> clear gap
    ] + [
        {"patient_id": f"p{i+82}", "gender": "male", "age_band": "60-74",
         "race": "Asian", "ethnicity": "Hispanic or Latino"}
        for i in range(18)
    ])

    benchmark = {
        "race": {
            "White": 0.576, "Black or African American": 0.134,
            "Asian": 0.059, "Other": 0.231,
        },
        "ethnicity": {"Hispanic or Latino": 0.185, "Not Hispanic or Latino": 0.815},
        "sex": {"female": 0.508, "male": 0.492},
        "age_band": {"18-29": 0.165, "30-44": 0.200, "45-59": 0.198, "60-74": 0.165, "75+": 0.072},
    }

    result = representativeness(pool_df, benchmark, threshold=0.05)

    score = result["overall_score"]
    assert 0.0 <= score <= 1.0, f"Score {score} outside [0, 1]"

    # Black or African American must appear as underserved (2% pool vs 13.4% benchmark >> 5pp gap)
    underserved_groups = [g["group"] for g in result["underserved_groups"]]
    assert "Black or African American" in underserved_groups, (
        f"Expected 'Black or African American' in underserved, got {underserved_groups}"
    )

    assert "dimensions" in result
    assert "race" in result["dimensions"]

    print(f"  PASS test_representativeness (score={score:.3f})")


# ── test: geography-linked diversity ─────────────────────────────────────────

def test_geography_diversity():
    from recruit.geo_diversity import projected_demographics, geography_diversity_gap

    state_benchmark = {
        "_default_sex": {"female": 0.5, "male": 0.5},
        "_default_age_band": {"18-29": 0.2, "30-44": 0.2, "45-59": 0.2, "60-74": 0.2, "75+": 0.2},
        "states": {
            "Massachusetts": {
                "race": {"White": 0.7, "Black or African American": 0.1, "Other": 0.2},
                "ethnicity": {"Hispanic or Latino": 0.1, "Not Hispanic or Latino": 0.9},
            },
            "Illinois": {
                "race": {"White": 0.5, "Black or African American": 0.3, "Other": 0.2},
                "ethnicity": {"Hispanic or Latino": 0.2, "Not Hispanic or Latino": 0.8},
            },
        },
    }
    # Massachusetts 60 / Illinois 40 + a non-US geography that must be excluded.
    allocation = [
        {"geography": "Massachusetts", "allocated_n": 60},
        {"geography": "Illinois", "allocated_n": 40},
        {"geography": "Ontario", "allocated_n": 10},
    ]

    projected, covered, excluded = projected_demographics(allocation, state_benchmark)
    # White = 0.6*0.7 + 0.4*0.5 = 0.62 ; Black = 0.6*0.1 + 0.4*0.3 = 0.18
    assert abs(projected["race"]["White"] - 0.62) < 1e-6, projected["race"]
    assert abs(projected["race"]["Black or African American"] - 0.18) < 1e-6
    assert covered == ["Massachusetts", "Illinois"]
    assert excluded == ["Ontario"]

    # National benchmark demands far more White -> White flagged underserved.
    national = {
        "race": {"White": 0.90, "Black or African American": 0.05, "Other": 0.05},
        "ethnicity": {"Hispanic or Latino": 0.15, "Not Hispanic or Latino": 0.85},
        "sex": {"female": 0.5, "male": 0.5},
        "age_band": {"18-29": 0.2, "30-44": 0.2, "45-59": 0.2, "60-74": 0.2, "75+": 0.2},
    }
    div = geography_diversity_gap(allocation, state_benchmark, national, threshold=0.05)
    groups = [g["group"] for g in div["underserved_groups"]]
    assert "White" in groups, f"Expected White underserved, got {groups}"
    # Ontario now resolves to Canada and is projected against Canada's census,
    # not excluded. Nothing should remain excluded.
    assert div["excluded_geographies"] == [], div["excluded_geographies"]
    assert 0.0 <= div["overall_score"] <= 1.0

    # Per-country breakdown: one US block, one Canada block.
    countries = {blk["country"] for blk in div["regions"]}
    assert {"US", "Canada"} <= countries, f"Expected US+Canada regions, got {countries}"
    assert "Ontario" in [g for blk in div["regions"] for g in blk["covered"]]

    print("  PASS test_geography_diversity")


# ── test: international benchmark resolution ──────────────────────────────────

def test_intl_benchmark():
    from recruit.intl_benchmark import resolve_country, load_country_benchmark, US, GENERIC

    assert resolve_country("California") == US
    assert resolve_country("Canada") == "Canada"
    assert resolve_country("Ontario") == "Canada"  # province resolved via country file
    assert resolve_country("Scotland") == "United Kingdom"
    assert resolve_country("UK") == "United Kingdom"
    assert resolve_country("United Kingdom") == "United Kingdom"
    assert resolve_country("Netherlands") == "Netherlands"
    assert resolve_country("Brazil") == GENERIC
    assert resolve_country("") == GENERIC

    # Each bundled benchmark loads and harmonized proportions sum ~1.0.
    for country in ("Canada", "Netherlands", "United Kingdom", GENERIC):
        bench = load_country_benchmark(country)
        nat = bench["national"]
        assert abs(sum(nat["race"].values()) - 1.0) < 0.02, (country, nat["race"])
        assert abs(sum(nat["ethnicity"].values()) - 1.0) < 0.02, (country, nat["ethnicity"])
        # Categories must be the US Core scheme.
        assert set(nat["ethnicity"]) == {"Hispanic or Latino", "Not Hispanic or Latino"}

    print("  PASS test_intl_benchmark")


# ── test: multi-country pool, nothing excluded ───────────────────────────────

def test_multicountry_no_exclusion():
    from recruit.geo_diversity import geography_diversity_gap
    from recruit.intl_benchmark import GENERIC

    state_benchmark = {
        "_default_sex": {"female": 0.5, "male": 0.5},
        "_default_age_band": {"18-29": 0.2, "30-44": 0.2, "45-59": 0.2, "60-74": 0.2, "75+": 0.2},
        "states": {
            "Massachusetts": {
                "race": {"White": 0.7, "Black or African American": 0.1, "Other": 0.2},
                "ethnicity": {"Hispanic or Latino": 0.1, "Not Hispanic or Latino": 0.9},
            },
        },
    }
    national = {
        "race": {"White": 0.576, "Black or African American": 0.134, "Other": 0.29},
        "ethnicity": {"Hispanic or Latino": 0.185, "Not Hispanic or Latino": 0.815},
        "sex": {"female": 0.508, "male": 0.492},
        "age_band": {"18-29": 0.165, "30-44": 0.200, "45-59": 0.198, "60-74": 0.165, "75+": 0.072},
    }
    allocation = [
        {"geography": "Massachusetts", "allocated_n": 40},
        {"geography": "Canada", "allocated_n": 30},
        {"geography": "Netherlands", "allocated_n": 20},
        {"geography": "Brazil", "allocated_n": 10},   # -> GENERIC fallback
    ]

    div = geography_diversity_gap(allocation, state_benchmark, national, threshold=0.05)
    assert div["excluded_geographies"] == [], div["excluded_geographies"]
    countries = {blk["country"] for blk in div["regions"]}
    assert {"US", "Canada", "Netherlands", GENERIC} == countries, countries
    # Aggregate score is the enrollment-weighted mean of per-country scores.
    assert div["overall_score"] is not None and 0.0 <= div["overall_score"] <= 1.0

    print("  PASS test_multicountry_no_exclusion")


# ── test: markdown export ─────────────────────────────────────────────────────

def test_report_markdown():
    from recruit.pipeline import RecruitmentReport
    from recruit.report_export import to_markdown

    report = RecruitmentReport(
        indication="Parkinson disease", phase="Phase 3", target_n=200,
        n_trials_found=12, hist_completion_rate=0.75,
        hist_stats={"completed": 6, "terminal_total": 8},
        ranked_sites=[{"state": "Massachusetts", "score": 88.0, "rationale": "Ranked #1: 5 precedent trials."}],
        sites_note="Ranked 2 geographies.",
        enrollment={"screen_needed": 667, "months_to_target": 9, "eligibility_rate": 0.3, "note": "demo"},
        diversity={"overall_score": 0.82, "covered_states": ["Massachusetts"],
                   "underserved_groups": [{"dimension": "race", "group": "White",
                                           "pool_pct": 0.62, "benchmark_pct": 0.90}]},
        outreach={"strategies": [], "general_recommendations": ["Monitor monthly."]},
    )
    md = to_markdown(report)
    for header in ["## 1.", "## 2.", "## 3.", "## 4.", "## 5."]:
        assert header in md, f"Missing section {header}"
    assert "Parkinson disease" in md
    print("  PASS test_report_markdown")


# ── test: outreach mock LLM ───────────────────────────────────────────────────

def test_recommend_outreach_mock():
    from recruit.outreach import recommend_outreach

    class MockLLM:
        def complete(self, messages, system=""):
            return '{"strategies": [{"dimension": "race", "group": "Black or African American", "channels": ["HBCU clinics"], "messaging": "Trust-building", "partners": ["NAACP"], "compliance_note": "FDA guidance 2022"}], "general_recommendations": ["Monitor monthly"]}'

    underserved = [
        {"dimension": "race", "group": "Black or African American",
         "pool_pct": 0.02, "benchmark_pct": 0.134, "gap": -0.114}
    ]
    result = recommend_outreach(underserved, "Parkinson disease", "Phase 2", llm=MockLLM())

    assert "strategies" in result
    assert len(result["strategies"]) == 1
    assert result["strategies"][0]["group"] == "Black or African American"
    assert "general_recommendations" in result

    print("  PASS test_recommend_outreach_mock")


# ── test: disease priors blend ───────────────────────────────────────────────

def test_disease_priors_blend():
    from recruit.diversity import load_disease_priors, lookup_disease_prior, blend_benchmark

    priors = load_disease_priors()
    assert "diseases" in priors, "disease_priors.json missing 'diseases' key"

    # case-insensitive lookup
    prior = lookup_disease_prior("parkinson disease", priors)
    assert prior is not None, "Parkinson disease prior not found"
    prior_upper = lookup_disease_prior("PARKINSON DISEASE", priors)
    assert prior_upper is not None, "Uppercase lookup failed"

    # unknown returns None
    assert lookup_disease_prior("Frobnication syndrome", priors) is None

    census = {
        "race": {"White": 0.576, "Black or African American": 0.134},
        "ethnicity": {"Hispanic or Latino": 0.185, "Not Hispanic or Latino": 0.815},
        "sex": {"female": 0.508, "male": 0.492},
        "age_band": {"18-29": 0.165, "30-44": 0.200, "45-59": 0.198, "60-74": 0.165, "75+": 0.072},
    }

    blended = blend_benchmark(census, prior)
    # age_band and sex overridden by Parkinson prior
    assert blended["age_band"] == prior["age_band"], "age_band not overridden"
    assert blended["sex"] == prior["sex"], "sex not overridden"
    # ethnicity/race fall back to census (not in Parkinson prior)
    assert blended["ethnicity"] == census["ethnicity"], "ethnicity should fall back to census"

    # None prior returns census unchanged
    assert blend_benchmark(census, None) is census

    print("  PASS test_disease_priors_blend")


# ── test: empty inputs handled gracefully ─────────────────────────────────────

def test_empty_inputs():
    from recruit.sites import extract_sites, rank_sites
    from recruit.enrollment import project_enrollment
    from recruit.diversity import representativeness
    import pandas as pd

    assert extract_sites([]).empty
    assert rank_sites(pd.DataFrame()).empty

    proj = project_enrollment(pd.DataFrame(), 100, None)
    assert proj["screen_needed"] == 0

    div = representativeness(pd.DataFrame(columns=["patient_id","gender","age_band","race","ethnicity"]), {})
    assert div["overall_score"] == 0.0

    print("  PASS test_empty_inputs")


# ── runner ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_rank_sites,
        test_project_enrollment,
        test_representativeness,
        test_geography_diversity,
        test_intl_benchmark,
        test_multicountry_no_exclusion,
        test_report_markdown,
        test_recommend_outreach_mock,
        test_empty_inputs,
        test_disease_priors_blend,
    ]
    print(f"Running {len(tests)} offline tests …\n")
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as exc:
            print(f"  FAIL {t.__name__}: {exc}")
            failed += 1

    print(f"\n{'All tests passed.' if not failed else f'{failed} test(s) FAILED.'}")
    sys.exit(failed)
