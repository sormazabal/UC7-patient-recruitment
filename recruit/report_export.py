"""Render a RecruitmentReport into a shareable Markdown brief.

Used by both the CLI (--out report.md) and the Streamlit download button.
# ponytail: Markdown + CSV cover demo sharing; add a PDF renderer only if a
# print-ready file is explicitly requested.
"""
from __future__ import annotations

from datetime import date


def _pct(x) -> str:
    return f"{x*100:.1f}%" if isinstance(x, (int, float)) else "N/A"


def to_markdown(report) -> str:
    """Assemble all five pipeline steps into a clean Markdown one-pager."""
    L: list[str] = []
    L.append(f"# UC7 Recruitment & Diversity Brief — {report.indication}")
    L.append("")
    L.append(f"_Generated {date.today().isoformat()} · {report.phase} · target N = {report.target_n:,}_")
    L.append("")

    # Step 1
    L.append("## 1. Precedent trials")
    L.append(f"- Trials found: **{report.n_trials_found}**")
    if report.hist_completion_rate is not None:
        s = report.hist_stats
        L.append(
            f"- Historical completion: **{_pct(report.hist_completion_rate)}** "
            f"({s.get('completed')}/{s.get('terminal_total')} terminal trials)"
        )
    else:
        L.append("- Historical completion: N/A (no terminal trials)")
    L.append("")

    # Step 2
    L.append("## 2. Site / geography ranking")
    L.append(f"_{report.sites_note}_")
    L.append("")
    top = report.ranked_sites[:10]
    if top:
        L.append("| # | Geography | Score | Why |")
        L.append("|---|-----------|-------|-----|")
        for i, sdict in enumerate(top, 1):
            geo = sdict.get("state", sdict.get("country", "—"))
            L.append(
                f"| {i} | {geo} | {sdict.get('score', 0):.1f} "
                f"| {sdict.get('rationale', '')} |"
            )
    L.append("")

    # Step 3
    L.append("## 3. Enrollment projection")
    e = report.enrollment
    L.append(f"- Patients to screen: **{e.get('screen_needed', 'N/A'):,}**")
    L.append(f"- Estimated months to target: **{e.get('months_to_target', 'N/A')}**")
    L.append(f"- Eligibility rate assumed: {_pct(e.get('eligibility_rate'))}")
    if e.get("note"):
        L.append(f"- _{e['note']}_")
    L.append("")

    # Step 4
    L.append("## 4. Diversity gap (geography-linked)")
    d = report.diversity
    score = d.get("overall_score")
    L.append(f"- Projected representativeness score: **{score:.3f}**" if score is not None
             else "- Representativeness score: N/A")
    if d.get("covered_states"):
        L.append(f"- Geographies projected: {', '.join(d['covered_states'])}")
    regions = d.get("regions", [])
    if len(regions) > 1:
        L.append("- Per country (vs own national census):")
        for blk in regions:
            rs = blk.get("overall_score")
            rs_txt = f"{rs:.3f}" if rs is not None else "N/A"
            L.append(f"  - {blk['label']}: {rs_txt} ({', '.join(blk['covered'])})")
    underserved = d.get("underserved_groups", [])
    if underserved:
        L.append("- **Underrepresented groups** (vs national census):")
        for g in underserved:
            loc = f" [{g['country']}]" if g.get("country") else ""
            L.append(
                f"  - {g['dimension']}/{g['group']}{loc}: "
                f"{_pct(g['pool_pct'])} projected vs {_pct(g['benchmark_pct'])} benchmark"
            )
    else:
        L.append("- Projected population broadly representative across dimensions.")
    if d.get("note"):
        L.append(f"- _{d['note']}_")
    L.append("")

    # Step 5
    L.append("## 5. Outreach recommendations")
    o = report.outreach
    strategies = o.get("strategies", [])
    if strategies:
        for s in strategies:
            L.append(f"### {s.get('dimension', '')} / {s.get('group', '')}")
            L.append(f"- **Channels:** {', '.join(s.get('channels', []))}")
            L.append(f"- **Messaging:** {s.get('messaging', '')}")
            L.append(f"- **Partners:** {', '.join(s.get('partners', []))}")
            L.append(f"- **Compliance:** {s.get('compliance_note', '')}")
            L.append("")
    for rec in o.get("general_recommendations", []):
        L.append(f"- {rec}")
    if o.get("error"):
        L.append(f"- _LLM unavailable: {o['error']}_")
    L.append("")

    L.append("---")
    L.append(
        "_UC7 MVP · ClinicalTrials.gov (public) + US Census benchmark · "
        "Not a substitute for professional clinical operations or regulatory guidance._"
    )
    return "\n".join(L)
