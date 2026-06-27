"""UC7 — Patient Recruitment & Diversity Optimization
Streamlit Community Cloud entry point.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Allow imports from UC7/ root when running as `streamlit run app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Load .env for local dev (no-op on Streamlit Cloud where secrets.toml is used)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from recruit.retrieval import fetch_trials, historical_success_rate
from recruit.sites import extract_sites, rank_sites
from recruit.enrollment import project_enrollment
from recruit.diversity import (
    load_pool_demographics, load_benchmark, representativeness,
    load_disease_priors, lookup_disease_prior, blend_benchmark,
)
from recruit.geo_diversity import load_state_benchmark, geography_diversity_gap
from recruit.outreach import recommend_outreach
from recruit.report_export import to_markdown
from recruit.pipeline import RecruitmentReport
from recruit.interpret import (
    completion_badge, representativeness_badge, timeline_badge,
    confidence_from_n, exec_summary,
)


@st.cache_data(show_spinner=False)
def _fetch_trials_cached(indication: str, phase: str):
    return fetch_trials(indication, max_results=100, phase=phase)

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="UC7 · Patient Recruitment & Diversity",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 Patient Recruitment & Diversity Optimization")
st.caption(
    "UCB AI Use Case 7 — ML ranks sites, predicts enrollment, identifies underserved "
    "populations, and recommends outreach strategies. "
    "**Data source:** ClinicalTrials.gov (public); synthetic patient pool (Synthea)."
)

# ── methodology & glossary (cross-cutting reference) ─────────────────────────
with st.expander("How to read this report — methodology & glossary"):
    st.markdown("""
**Data sources**
- **ClinicalTrials.gov v2 API** — public registry; precedent trials queried by indication + phase.
- **US Census 2020** — national demographic benchmark for diversity analysis.
- **Disease-specific epidemiology priors** — blended on top of Census when available.
- **Synthea FHIR R4** — synthetic patient pool (optional overlay, not real-world data).

**Site score (0–100)**
Composite score per geography weighted across four dimensions:

| Factor | Weight | What it measures |
|---|---|---|
| Number of trials | 35% | How frequently a region hosts this indication |
| Trial completion rate | 35% | Historical ability to complete enrolled trials |
| Total enrollment | 20% | Absolute patient volume at this geography |
| Median enrollment per trial | 10% | Typical throughput per site |

**Representativeness score (0–1)**
Total Variation Distance (TVD) between projected patient demographics and the benchmark,
converted to a 0–1 score (1 = perfect match, 0 = maximally divergent).
Computed per demographic dimension (race, ethnicity, sex, age) then averaged.

**Screening funnel**
`Patients to screen = Target N ÷ Eligibility rate`
The eligibility rate is your estimate of what fraction of screened patients will pass
inclusion/exclusion criteria.

**Confidence levels**
| Precedent trials | Confidence |
|---|---|
| ≥ 10 | 🟢 High |
| 3–9 | 🟠 Moderate |
| 1–2 | 🔴 Low — interpret with caution |
| 0 | ⚫ No precedent — speculative |

**Limitations**
- Site ranking uses trial-level CT.gov enrollment data, not per-site real-world data.
- Geographic diversity reflects site-selection decisions, not per-patient demographics.
- Outreach strategies are AI-generated and require IRB and regulatory review before use.
- Timeline estimates assume uniform monthly accrual across sites.
""")

# ── sidebar: inputs ───────────────────────────────────────────────────────────
_disease_priors = load_disease_priors()
_KNOWN_DISEASES = sorted(_disease_priors.get("diseases", {}).keys())
_OTHER_SENTINEL = "Other (type your own)"

with st.sidebar:
    st.header("Trial Parameters")
    _indication_choice = st.selectbox(
        "Indication / Condition",
        options=_KNOWN_DISEASES + [_OTHER_SENTINEL],
        index=_KNOWN_DISEASES.index("Parkinson disease") if "Parkinson disease" in _KNOWN_DISEASES else 0,
    )
    if _indication_choice == _OTHER_SENTINEL:
        indication = st.text_input("Custom indication", value="")
    else:
        indication = _indication_choice
    phase = st.selectbox("Phase", ["Phase 1", "Phase 2", "Phase 3", "Phase 4"], index=1)
    target_n = st.number_input("Target enrollment (N)", min_value=10, max_value=5000, value=200, step=10)
    top_k = st.slider("Top sites to rank", min_value=3, max_value=20, value=10)
    eligibility_rate = st.slider(
        "Est. eligibility rate",
        min_value=0.05, max_value=0.80, value=0.30, step=0.05,
        help="Fraction of screened patients expected to meet inclusion/exclusion criteria. "
             "E.g. 0.30 means 1 in 3 screened will qualify.",
    )
    run_btn = st.button("Run Analysis", type="primary", use_container_width=True)

_current_params = (indication, phase, int(target_n), top_k, eligibility_rate)
if run_btn:
    st.session_state["_uc7_ran"] = True
    st.session_state["_uc7_params"] = _current_params

_params_match = st.session_state.get("_uc7_params") == _current_params
if not run_btn and not (st.session_state.get("_uc7_ran") and _params_match):
    st.info("Configure parameters in the sidebar and click **Run Analysis** to start.", icon="👈")
    st.stop()

# Reserve exec-summary banner slot — populated after Step 4 computes diversity.
_exec_banner = st.empty()

# ── Step 1: Fetch precedents ──────────────────────────────────────────────────
st.subheader("Step 1 — Precedent Trials")
st.caption(
    "Historical trials matching this indication and phase on ClinicalTrials.gov. "
    "Used to assess **feasibility**: if similar trials completed enrollment at high rates, "
    "your enrollment goal is realistic. Low completion rate or few precedents = higher risk."
)

with st.spinner(f"Fetching **{phase}** trials for **{indication}** from ClinicalTrials.gov …"):
    trials = _fetch_trials_cached(indication, phase)

hist_rate, hist_stats = historical_success_rate(trials)
rate_emoji, rate_label = completion_badge(hist_rate)
conf_emoji, conf_label = confidence_from_n(len(trials))

col1, col2, col3 = st.columns(3)
col1.metric(
    "Trials found",
    len(trials),
    help=f"Number of {phase} trials for '{indication}' returned by ClinicalTrials.gov. "
         f"Confidence: {conf_emoji} {conf_label}.",
)
col2.metric(
    "Completed",
    hist_stats.get("completed", 0),
    help="Trials with CT.gov status 'Completed'. Numerator for the historical completion rate.",
)
col3.metric(
    "Historical completion rate",
    f"{rate_emoji} {hist_rate*100:.0f}% — {rate_label}" if hist_rate is not None else "N/A",
    help="Completed ÷ total trials with a terminal status. "
         "🟢 ≥70%: strong precedent. 🟠 40–70%: moderate. 🔴 <40%: high-risk.",
)

# Low-confidence warning
if len(trials) < 3:
    st.warning(
        f"{conf_emoji} **{conf_label.capitalize()}** — only {len(trials)} precedent trial(s) found. "
        "Completion rate and site rankings may not be representative. "
        "Consider broadening the indication or checking manual sources.",
        icon="⚠️",
    )

if not trials:
    st.warning("No trials found. Try a different indication.")
    st.stop()

# Drill-down: auditable trial list
with st.expander(f"See all {len(trials)} precedent trials"):
    trial_rows = []
    for t in trials:
        proto = t.get("protocolSection", {})
        id_mod = proto.get("identificationModule", {})
        stat_mod = proto.get("statusModule", {})
        design_mod = proto.get("designModule", {})
        nct_id = id_mod.get("nctId", "")
        trial_rows.append({
            "NCT ID": nct_id,
            "Title": id_mod.get("briefTitle", "—"),
            "Status": stat_mod.get("overallStatus", "—"),
            "Enrollment": design_mod.get("enrollmentInfo", {}).get("count", "—"),
            "_url": f"https://clinicaltrials.gov/study/{nct_id}" if nct_id else "",
        })
    if trial_rows:
        header = "<tr><th>NCT ID</th><th>Title</th><th>Status</th><th>Enrollment</th></tr>"
        body = "".join(
            f"<tr><td>{r['NCT ID']}</td>"
            f"<td><a href='{r['_url']}' target='_blank'>{r['Title']}</a></td>"
            f"<td>{r['Status']}</td><td>{r['Enrollment']}</td></tr>"
            for r in trial_rows
        )
        st.markdown(
            f"<table style='width:100%;border-collapse:collapse'>"
            f"<thead style='background:#1e1e1e'>{header}</thead>"
            f"<tbody>{body}</tbody></table>",
            unsafe_allow_html=True,
        )
    else:
        st.caption("No structured trial data available.")

# ── Step 2: Site ranking ──────────────────────────────────────────────────────
st.subheader("Step 2 — Site / Geography Ranking")
st.caption(
    "Geographies (US states + international regions) ranked by their ability to deliver patients "
    "for this trial, based on how often they host this indication, their historical completion rate, "
    "and patient volume. **Higher score = stronger site candidate.** "
    "Use the rankings table to select sites; use the map for geographic spread."
)

sites_df = extract_sites(trials)

if sites_df.empty:
    st.warning("No location data found in the fetched trials.")
else:
    ranked_df = rank_sites(sites_df, by="state")

    # Count US states vs international for context
    _us_states = ranked_df[ranked_df["state"].str.len() == 2]["state"].nunique() if not ranked_df.empty else 0
    _intl = len(ranked_df) - _us_states if not ranked_df.empty else 0

    col_a, col_b, col_c = st.columns(3)
    col_a.metric(
        "Site records extracted",
        len(sites_df),
        help="Raw location records parsed from the precedent trials. "
             "One trial may list many sites. This is a processing stat, not a target count.",
    )
    col_b.metric(
        "Geographies ranked",
        len(ranked_df),
        help=f"Unique geographies after aggregation: "
             f"~{_us_states} US states + ~{_intl} international regions. "
             "Each is scored independently against its own trial history.",
    )
    top1 = ranked_df.iloc[0] if not ranked_df.empty else None
    _top_score = top1["score"] if top1 is not None and "score" in top1 else None
    _top_rationale = top1.get("rationale", "") if top1 is not None else ""
    col_c.metric(
        "Top-ranked geography",
        top1["state"] if top1 is not None and "state" in top1 else "—",
        help=(
            f"Score: {_top_score:.0f}/100. {_top_rationale}"
            if _top_score is not None else "No ranking data available."
        ),
    )

    with st.expander("Score methodology — how the 0-100 site score is calculated", expanded=False):
        st.markdown("""
| Factor | Weight | Source |
|---|---|---|
| Number of trials hosting this indication | **35%** | CT.gov trial count per geography |
| Historical trial completion rate | **35%** | CT.gov terminal-status ratio |
| Total patient enrollment (all trials) | **20%** | CT.gov enrollment figures |
| Median enrollment per trial | **10%** | CT.gov enrollment figures |

Scores are normalized 0–100 across all ranked geographies (100 = best available, not absolute benchmark).
A geography with no enrollment data may score lower even if historically reliable.
""")

    tab_table, tab_map = st.tabs(["Rankings table", "Map"])

    with tab_table:
        display_cols = [c for c in ["state", "score", "rationale", "n_trials", "completion_rate",
                                     "total_enrollment", "median_enrollment"] if c in ranked_df.columns]
        col_cfg: dict = {
            "state": st.column_config.TextColumn(
                "Geography",
                help="US state abbreviation or country/region name.",
            ),
            "score": st.column_config.ProgressColumn(
                "Score (0–100)",
                help="Composite site attractiveness score. Higher = stronger candidate.",
                min_value=0, max_value=100, format="%.0f",
            ),
            "rationale": st.column_config.TextColumn(
                "Why this site",
                help="Plain-language summary of the geography's strongest factors.",
            ),
            "n_trials": st.column_config.NumberColumn(
                "Precedent trials",
                help="Number of precedent trials that included sites in this geography.",
            ),
            "completion_rate": st.column_config.NumberColumn(
                "Completion rate",
                help="Fraction of those trials that reached Completed status.",
                format="%.0f%%",
            ),
            "total_enrollment": st.column_config.NumberColumn(
                "Total enrollment",
                help="Sum of enrolled patients across all precedent trials at this geography.",
            ),
            "median_enrollment": st.column_config.NumberColumn(
                "Median enrollment / trial",
                help="Typical patient volume per trial — proxy for site throughput.",
            ),
        }
        # Multiply completion_rate by 100 for display if it's stored as 0-1
        display_df = ranked_df[display_cols].head(top_k).copy()
        if "completion_rate" in display_df.columns and display_df["completion_rate"].max() <= 1.0:
            display_df["completion_rate"] = display_df["completion_rate"] * 100
        st.dataframe(
            display_df,
            column_config={k: v for k, v in col_cfg.items() if k in display_df.columns},
            use_container_width=True,
            hide_index=True,
        )

    with tab_map:
        map_df = ranked_df.head(top_k).dropna(subset=["mean_lat", "mean_lon"]).rename(
            columns={"mean_lat": "latitude", "mean_lon": "longitude"}
        )
        if map_df.empty:
            st.info("No geoPoint data available for the top sites.")
        elif "score" in map_df.columns:
            bins = [-0.1, 33, 66, 100.1]
            colors = ["#e7ba52", "#ff7f0e", "#d62728"]  # low, mid, high
            map_df["color"] = pd.cut(map_df["score"], bins=bins, labels=colors).astype(str)
            map_df["size"] = 20000 + map_df["score"] * 1500
            st.map(map_df, latitude="latitude", longitude="longitude",
                   color="color", size="size", zoom=3)
            st.caption("🔴 high · 🟠 medium · 🟡 lower priority — bigger dot = higher score")
        else:
            st.map(map_df[["latitude", "longitude"]], zoom=3)
            st.caption("Each point = a top-ranked state/region centroid.")

# ── Step 3: Enrollment projection ────────────────────────────────────────────
st.subheader("Step 3 — Enrollment Projection")
st.caption(
    "Translates your target enrollment into a screening requirement and timeline estimate, "
    "then allocates the target across top-ranked sites. "
    f"**Funnel:** target {int(target_n):,} enrolled ÷ {eligibility_rate:.0%} eligibility rate "
    f"= patients to screen. Timeline assumes uniform monthly accrual based on historical rates."
)

ranked_for_proj = ranked_df if not sites_df.empty else pd.DataFrame()
proj = project_enrollment(ranked_for_proj, target_n, hist_rate, top_k=top_k, eligibility_rate=eligibility_rate)

months = proj.get("months_to_target")
t_emoji, t_label = timeline_badge(months)

col_p1, col_p2, col_p3 = st.columns(3)
col_p1.metric(
    "Patients to screen",
    f"{proj['screen_needed']:,}",
    help=f"Target {int(target_n):,} ÷ eligibility rate {eligibility_rate:.0%}. "
         "Increase eligibility rate or broaden protocol I/E criteria to reduce screening burden.",
)
col_p2.metric(
    "Est. months to target",
    f"{t_emoji} {months} — {t_label}" if months not in (None, "N/A") else "N/A",
    help="Estimated calendar months to enroll target N, assuming uniform accrual across sites. "
         "🟢 ≤12 months: on-track. 🟠 12–24: extended. 🔴 >24: at-risk. "
         "Actual timelines depend on site activation and regulatory approvals.",
)
col_p3.metric(
    "Target enrolled",
    f"{proj['target_n']:,}",
    help="Your input enrollment target (N). Allocated proportionally across top-ranked sites by score.",
)

if proj["top_sites"]:
    alloc_df = pd.DataFrame(proj["top_sites"])
    display_alloc = [c for c in ["geography", "score", "allocated_n", "n_trials", "completion_rate"]
                     if c in alloc_df.columns]
    alloc_display = alloc_df[display_alloc].copy()
    if "completion_rate" in alloc_display.columns and alloc_display["completion_rate"].max() <= 1.0:
        alloc_display["completion_rate"] = alloc_display["completion_rate"] * 100
    alloc_cfg = {
        "geography": st.column_config.TextColumn("Geography"),
        "score": st.column_config.ProgressColumn("Score (0–100)", min_value=0, max_value=100, format="%.0f"),
        "allocated_n": st.column_config.NumberColumn(
            "Allocated N",
            help="Patients allocated to this site proportional to its score share.",
        ),
        "n_trials": st.column_config.NumberColumn("Precedent trials"),
        "completion_rate": st.column_config.NumberColumn("Completion rate", format="%.0f%%"),
    }
    st.dataframe(
        alloc_display,
        column_config={k: v for k, v in alloc_cfg.items() if k in alloc_display.columns},
        use_container_width=True,
        hide_index=True,
    )

st.caption(f"_{proj.get('note', '')}_")

# ── Step 4: Diversity gap analysis (geography-linked) ────────────────────────
st.subheader("Step 4 — Diversity Gap Analysis (geography-linked)")

_BENCHMARK_PATH = Path(__file__).resolve().parent / "data" / "benchmarks" / "us_census.json"
_SYNTHEA_DIR = Path(__file__).resolve().parent / "data" / "synthea"
_pool_available = _SYNTHEA_DIR.exists() and any(_SYNTHEA_DIR.glob("*.json"))

national_benchmark = load_benchmark(_BENCHMARK_PATH)
_prior = lookup_disease_prior(indication, _disease_priors)
effective_benchmark = blend_benchmark(national_benchmark, _prior)

if _prior:
    _overridden_dims = sorted(d for d in ("race", "ethnicity", "sex", "age_band") if d in _prior)
    st.caption(
        f"Benchmark: **{indication} epidemiology** ({', '.join(_overridden_dims)}) blended with US Census. "
        "Underrepresentation is relative to the disease-affected population."
    )
else:
    st.caption(
        "Benchmark: **US Census 2020** (no disease-specific prior for this indication). "
        "Underrepresentation is relative to the general US population."
    )

allocation = proj.get("top_sites", [])
div = geography_diversity_gap(allocation, load_state_benchmark(), effective_benchmark)

score_d = div.get("overall_score")
underserved = div.get("underserved_groups", [])
rep_emoji, rep_label = representativeness_badge(score_d)

col_d1, col_d2, col_d3 = st.columns(3)
col_d1.metric(
    "Geographies projected",
    len(div.get("covered_states", [])),
    help="Number of distinct states/regions in the enrollment allocation. "
         "Wider geographic spread generally improves demographic diversity.",
)
col_d2.metric(
    "Projected representativeness",
    f"{rep_emoji} {score_d:.2f} — {rep_label}" if score_d is not None else "N/A",
    help="How closely the projected patient mix matches the benchmark (0–1). "
         "1.0 = perfect match. Computed as 1 − TVD averaged across race, ethnicity, sex, and age. "
         "🟢 ≥0.85: broadly representative. 🟠 0.65–0.85: partial gaps. 🔴 <0.65: significant gaps.",
)
col_d3.metric(
    "Underrepresented groups",
    len(underserved),
    help="Demographic groups where the projected % is more than 5 percentage points below "
         "the benchmark. Each flagged group is a candidate for targeted outreach (Step 5).",
)

regions = div.get("regions", [])
if len(regions) > 1:
    st.markdown("**Per country** (each compared to its own national census):")
    region_rows = [
        {
            "Country": blk["label"],
            "Score": blk["overall_score"],
            "Geographies": ", ".join(blk["covered"]) or "—",
        }
        for blk in regions
    ]
    region_display = pd.DataFrame(region_rows)
    st.dataframe(
        region_display,
        column_config={
            "Score": st.column_config.ProgressColumn("Score (0–1)", min_value=0, max_value=1, format="%.2f"),
        },
        hide_index=True,
        use_container_width=True,
    )

if score_d is None:
    st.info(div.get("note", "Geography-linked diversity unavailable for this query."), icon="🌍")
else:
    for dim_name, dim_data in div.get("dimensions", {}).items():
        with st.expander(f"{dim_name.capitalize()} distribution", expanded=(dim_name == "race")):
            gaps = dim_data.get("gaps", {})
            if gaps:
                _bench_label = f"{indication} Benchmark (%)" if _prior else "US Census Benchmark (%)"
                bar_data = pd.DataFrame([
                    {"Group": g, "Projected (%)": round(v["pool_pct"] * 100, 1),
                     _bench_label: round(v["benchmark_pct"] * 100, 1)}
                    for g, v in gaps.items()
                ]).set_index("Group")
                st.bar_chart(bar_data)
            st.caption(f"Dimension score: {dim_data.get('dim_score', 'N/A')} | TVD: {dim_data.get('tvd', 'N/A')}")

    if underserved:
        st.warning(
            "**Underrepresented groups** (projected % is >5 pp below benchmark):\n\n"
            + "\n".join(
                f"- **{g['group']}** ({g['dimension']}"
                + (f", {g['country']}" if g.get("country") else "")
                + f"): projected {g['pool_pct']*100:.1f}% vs benchmark {g['benchmark_pct']*100:.1f}%"
                for g in underserved
            ),
            icon="⚠️",
        )
    else:
        st.success("Projected population is broadly representative across all dimensions.", icon="✅")

    st.caption(f"_{div.get('note', '')}_")

# Optional secondary overlay: screened synthetic patient pool, if present.
div_pool = {}
if _pool_available:
    pool_df = load_pool_demographics(_SYNTHEA_DIR)
    div_pool = representativeness(pool_df, effective_benchmark)
    with st.expander("Optional overlay — screened synthetic patient pool (Synthea)"):
        p_score = div_pool.get("overall_score")
        p_rep_emoji, p_rep_label = representativeness_badge(p_score)
        st.metric(
            "Pool representativeness",
            f"{p_rep_emoji} {p_score:.2f} — {p_rep_label}" if p_score is not None else "N/A",
            help="Representativeness of the Synthea synthetic patient pool vs the same benchmark. "
                 "This is a secondary signal; the geography-linked score above is primary.",
        )
        p_under = div_pool.get("underserved_groups", [])
        if p_under:
            st.markdown("\n".join(
                f"- **{g['group']}** ({g['dimension']}): "
                f"pool {g['pool_pct']*100:.1f}% vs benchmark {g['benchmark_pct']*100:.1f}%"
                for g in p_under
            ))
        else:
            st.caption("Pool broadly representative.")

# ── Executive summary banner (populated after all steps compute) ──────────────
_top_name = top1["state"] if top1 is not None and "state" in top1 else None
_top_sc = top1["score"] if top1 is not None and "score" in top1 else None
_months = proj.get("months_to_target")
_screen = proj.get("screen_needed")
_summary = exec_summary(
    indication=indication,
    phase=phase,
    target_n=int(target_n),
    n_trials=len(trials),
    hist_rate=hist_rate,
    top_region=_top_name,
    top_region_score=_top_sc,
    screen_needed=_screen,
    months_to_target=_months,
    n_underserved=len(underserved),
)
_banner_color = "error" if len(underserved) > 0 or hist_rate is not None and hist_rate < 0.4 else \
    "warning" if hist_rate is not None and hist_rate < 0.7 else "success"
with _exec_banner.container():
    if _banner_color == "success":
        st.success(_summary, icon="📋")
    elif _banner_color == "warning":
        st.warning(_summary, icon="📋")
    else:
        st.info(_summary, icon="📋")

# ── Step 5: Outreach recommendations ─────────────────────────────────────────
st.subheader("Step 5 — Outreach Recommendations")

_outreach_key = ("_uc7_outreach", indication, phase, json.dumps(underserved, sort_keys=True))
if run_btn or _outreach_key not in st.session_state:
    with st.spinner("Generating outreach strategies via LLM …"):
        try:
            from recruit.llm import default_client
            llm = default_client()
            outreach = recommend_outreach(underserved, indication, phase, llm=llm)
            llm_available = True
        except RuntimeError as e:
            outreach = {"strategies": [], "general_recommendations": [str(e)], "error": str(e)}
            llm_available = False
    st.session_state[_outreach_key] = (outreach, llm_available)
else:
    outreach, llm_available = st.session_state[_outreach_key]

if not llm_available:
    st.error(f"LLM unavailable: {outreach.get('error')}. Add an API key to .env or Streamlit secrets.")
else:
    strategies = outreach.get("strategies", [])
    if strategies:
        st.caption(
            f"Targeted strategies for {len(strategies)} underrepresented group(s). "
            "All recommendations require IRB and regulatory review before implementation."
        )
        for s in strategies:
            with st.expander(f"**{s.get('group', 'Group')}** ({s.get('dimension', '')})"):
                st.markdown(f"**Channels:** {', '.join(s.get('channels', []))}")
                st.markdown(f"**Messaging:** {s.get('messaging', '')}")
                st.markdown(f"**Partners:** {', '.join(s.get('partners', []))}")
                st.info(f"**Compliance note:** {s.get('compliance_note', '')}", icon="⚖️")
    else:
        st.success("No targeted outreach needed — projected population is broadly representative.", icon="✅")

    general = outreach.get("general_recommendations", [])
    if general:
        st.markdown("**General recommendations:**")
        for rec in general:
            st.markdown(f"- {rec}")

    with st.expander("Raw LLM response (JSON)"):
        st.json(outreach)

# ── Export: shareable brief + rankings CSV ───────────────────────────────────
st.divider()
st.subheader("Export")
_report = RecruitmentReport(
    indication=indication, phase=phase, target_n=int(target_n),
    n_trials_found=len(trials), hist_completion_rate=hist_rate, hist_stats=hist_stats,
    ranked_sites=ranked_df.to_dict(orient="records") if not sites_df.empty else [],
    sites_note=f"Ranked {0 if sites_df.empty else len(ranked_df)} geographies.",
    enrollment=proj, diversity=div, diversity_pool=div_pool, outreach=outreach,
)
col_e1, col_e2 = st.columns(2)
col_e1.download_button(
    "⬇️ Markdown brief", data=to_markdown(_report),
    file_name=f"uc7_brief_{indication.replace(' ', '_')}.md", mime="text/markdown",
    use_container_width=True,
)
if not sites_df.empty:
    col_e2.download_button(
        "⬇️ Rankings CSV", data=ranked_df.to_csv(index=False),
        file_name=f"uc7_rankings_{indication.replace(' ', '_')}.csv", mime="text/csv",
        use_container_width=True,
    )

st.divider()
st.caption(
    "UC7 MVP · Data: ClinicalTrials.gov (public) + US Census 2020 · "
    "AI-generated outreach requires IRB and regulatory review · "
    "Not a substitute for professional clinical operations guidance."
)
